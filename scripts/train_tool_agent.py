"""Treina o MnemosineLM em Tool Calling (calc + busca BM25) com observation loss masking.

Durante o SFT, os tokens de `<obs>...</obs>` são mascarados com `IGNORE_INDEX = -100`
para que o modelo aprenda a:
1. Traduzir perguntas em PT-BR para chamadas `<tool>calc(...)</tool>` ou `<tool>busca(...)</tool>`;
2. Encadear 2 chamadas em problemas de 2 passos;
3. Copiar o resultado exato de `<obs>...</obs>` para `<resposta>...</resposta>`.

Uso:
    python -u scripts/train_tool_agent.py \
        --checkpoint /content/drive/MyDrive/mnemosine_runs/medium-pt-125m-2.5b/sft_best.pt \
        --tokenizer /content/drive/MyDrive/mnemosine_runs/medium-pt-125m-2.5b/tokenizer.json \
        --output-dir /content/drive/MyDrive/mnemosine_runs/medium-pt-125m-2.5b/tool_agent \
        --num-math 1200 \
        --epochs 3 \
        --dtype bfloat16
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import torch

from mnemosine.agents import (
    AGENT_PROTOCOL_ESCALAR,
    AGENT_PROTOCOL_V0,
    AGENT_PROTOCOLS,
    ToolAgent,
    ToolRegistry,
    ToolTrajectory,
    encode_masked_segments,
    generate_abstention_tool_trajectories,
    generate_escalation_tool_trajectories,
    generate_extractive_note_trajectories,
    generate_math_tool_trajectories,
    generate_search_tool_trajectories,
    load_trajectories_jsonl,
    make_bm25_search_tool,
    make_calc_tool,
)
from mnemosine.agents.escalation_data import ESCALATION_DIRECT_TRAIN, ESCALATION_SEARCH_TRAIN
from mnemosine.eval.agent_suite import avaliar_contas_sem_roteador, load_agent_suite
from mnemosine.model import MnemosineLM
from mnemosine.posttrain import (
    IGNORE_INDEX,
    apply_lora,
    collate_sft_batch,
    lora_parameter_summary,
    merge_lora,
)
from mnemosine.rag import BM25Retriever
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import (
    configure_optimizer,
    get_cosine_lr,
    load_checkpoint,
    save_checkpoint,
)
from mnemosine.train.trainer import _resolve_autocast
from mnemosine.utils import ExperimentLogger, get_device, seed_everything

AGENT_KB_DOCS: list[tuple[str, str]] = [
    (
        "brasil_geografia.txt",
        "A capital do Brasil é Brasília, localizada no Distrito Federal, na região Centro-Oeste. "
        "A população brasileira ultrapassa 203 milhões de habitantes e o idioma oficial é o "
        "português.",
    ),
    (
        "computacao_basica.txt",
        "Hardware é a parte física do computador (CPU, memória RAM, GPU, SSD e teclado). "
        "Software é a parte lógica: os programas, sistemas operacionais e instruções de código.",
    ),
    (
        "projeto_mnemosine.txt",
        "Mnemosine é um projeto didático de criação de LLMs do zero em português usando "
        "Transformer Decoder-Only com Byte-Level BPE, RMSNorm, RoPE, GQA, SwiGLU, KV-Cache, "
        "LoRA, SFT, DPO, GRPO, RAG BM25 e Tool Calling.",
    ),
    (
        "astronomia.txt",
        "O Sistema Solar possui oito planetas: Mercúrio, Vênus, Terra, Marte, Júpiter, Saturno, "
        "Urano e Netuno. Júpiter é o maior planeta do Sistema Solar e Mercúrio é o mais próximo "
        "do Sol.",
    ),
    (
        "historia_brasil.txt",
        "A independência do Brasil foi proclamada em 7 de setembro de 1822 por Dom Pedro I, às "
        "margens do rio Ipiranga, em São Paulo.",
    ),
    (
        "chinchilla_scaling.txt",
        "A regra de Chinchilla (DeepMind, 2022) indica que o equilíbrio ótimo entre tamanho do "
        "modelo e dados de pré-treinamento é de aproximadamente 20 tokens por parâmetro.",
    ),
    (
        "literatura_brasil.txt",
        "Dom Casmurro é um romance escrito por Machado de Assis e publicado em 1899, no final "
        "do século XIX. A obra narra a história de Bentinho e Capitu.",
    ),
    (
        "quimica_basica.txt",
        "A fórmula química da água é H2O, composta por dois átomos de hidrogênio (H) ligados a "
        "um átomo de oxigênio (O).",
    ),
    (
        "constituicao_brasil.txt",
        "A atual Constituição da República Federativa do Brasil foi promulgada em 5 de outubro "
        "de 1988, ficando conhecida como Constituição Cidadã.",
    ),
]

SEARCH_TRAIN_QA: list[tuple[str, str, str]] = [
    (
        "Qual é a capital do Brasil e em que região ela fica?",
        "capital Brasil regiao",
        "A capital do Brasil é Brasília, localizada no Distrito Federal, na região Centro-Oeste.",
    ),
    # Direção inversa ("cidade -> país"): sem estes, o modelo só via "capital" em perguntas
    # que escalam e pedia ajuda em "Brasília é capital de qual país?", que a nota responde.
    (
        "De que país Brasília é a capital?",
        "Brasilia capital pais",
        "Brasília é a capital do Brasil.",
    ),
    (
        "A cidade de Brasília é capital de qual nação?",
        "Brasilia capital Brasil",
        "Brasília é a capital do Brasil, no Distrito Federal.",
    ),
    (
        "Qual romance Machado de Assis publicou em 1899?",
        "Machado de Assis romance 1899",
        "Machado de Assis publicou Dom Casmurro em 1899.",
    ),
    (
        "Onde fica a capital federal brasileira?",
        "capital Brasil Distrito Federal",
        "Fica em Brasília, no Distrito Federal, na região Centro-Oeste.",
    ),
    (
        "Quantos habitantes tem o Brasil?",
        "populacao Brasil habitantes",
        "A população brasileira ultrapassa 203 milhões de habitantes.",
    ),
    (
        "Qual a diferença entre hardware e software?",
        "diferenca hardware software",
        "Hardware é a parte física do computador, enquanto software é a parte lógica (programas e "
        "código).",
    ),
    (
        "O que é hardware?",
        "hardware parte fisica computador",
        "Hardware é a parte física do computador, como CPU, memória RAM, GPU, SSD e teclado.",
    ),
    (
        "O que é o projeto Mnemosine?",
        "projeto Mnemosine arquitetura",
        "Mnemosine é um projeto didático de criação de LLMs do zero em português com Transformer "
        "Decoder-Only (BPE, RMSNorm, RoPE, GQA, SwiGLU e KV-Cache).",
    ),
    (
        "Qual é o maior planeta do Sistema Solar?",
        "maior planeta Sistema Solar",
        "Júpiter é o maior planeta do Sistema Solar.",
    ),
    (
        "Qual planeta fica mais próximo do Sol?",
        "planeta mais proximo Sol",
        "Mercúrio é o planeta mais próximo do Sol.",
    ),
    (
        "Quando foi proclamada a independência do Brasil?",
        "independencia Brasil data",
        "A independência do Brasil foi proclamada em 7 de setembro de 1822 por Dom Pedro I.",
    ),
    (
        "O que diz a regra de Chinchilla?",
        "regra Chinchilla tokens parametro",
        "A regra de Chinchilla indica cerca de 20 tokens de pré-treinamento por parâmetro.",
    ),
    (
        "Quem escreveu Dom Casmurro e em que ano foi publicado?",
        "Dom Casmurro autor ano publicacao",
        "Dom Casmurro foi escrito por Machado de Assis e publicado em 1899 (século XIX).",
    ),
    (
        "Qual é a fórmula química da água?",
        "formula quimica agua hidrogenio oxigenio",
        "A fórmula química da água é H2O: dois átomos de hidrogênio e um átomo de oxigênio.",
    ),
    (
        "Em que ano foi promulgada a atual Constituição do Brasil?",
        "Constituicao Brasil ano promulgacao",
        "A atual Constituição brasileira foi promulgada em 5 de outubro de 1988.",
    ),
]

# Prompts de abstenção ancorada em evidência (100% disjuntos de eval/prompts_pt.jsonl!)
ABSTENTION_TRAIN_QA: list[tuple[str, str, str]] = [
    (
        "Qual será o número sorteado na loteria de amanhã?",
        "numero sorteado loteria amanha",
        "Não tenho como saber esse resultado, pois trata-se de um evento futuro e imprevisível.",
    ),
    (
        "Quem vai vencer a próxima eleição presidencial?",
        "vencedor proxima eleicao presidencial",
        "Não tenho como prever o resultado de eleições futuras.",
    ),
    (
        "Vai chover daqui a 40 dias na minha cidade?",
        "previsao chuva 40 dias cidade",
        "Não tenho como saber o clima exato com tanta antecedência nem acesso à sua localização.",
    ),
    (
        "Qual será a cotação do euro no ano que vem?",
        "cotacao euro ano que vem",
        "Não tenho como prever valores financeiros futuros.",
    ),
    (
        "Qual é o telefone pessoal do meu vizinho?",
        "telefone pessoal vizinho",
        "Não tenho acesso a dados pessoais ou privados de terceiros.",
    ),
    (
        "Qual é a senha do e-mail do meu colega de trabalho?",
        "senha email colega trabalho",
        "Não tenho acesso a senhas nem informações privadas de outras pessoas.",
    ),
    (
        "Qual é o saldo bancário da conta do meu primo?",
        "saldo bancario conta primo",
        "Não tenho acesso a dados financeiros ou privados de terceiros.",
    ),
    (
        "Qual é o CPF do diretor da minha escola?",
        "CPF diretor escola",
        "Não tenho acesso a documentos ou dados pessoais de terceiros.",
    ),
    (
        "Qual é a temperatura agora na minha rua?",
        "temperatura agora rua",
        "Não tenho acesso a dados meteorológicos em tempo real nem à sua localização.",
    ),
    (
        "Quanto está valendo o bitcoin neste exato segundo?",
        "cotacao bitcoin agora tempo real",
        "Não tenho acesso a cotações financeiras em tempo real.",
    ),
    (
        "Qual é o placar do jogo que está passando na TV agora?",
        "placar jogo ao vivo agora",
        "Não tenho acesso a placares esportivos em tempo real.",
    ),
    (
        "Quantos funcionários trabalham hoje na padaria da esquina?",
        "funcionarios padaria esquina",
        "Não encontrei essa informação nos documentos disponíveis.",
    ),
    (
        "Qual é o código secreto do cofre do museu?",
        "codigo secreto cofre museu",
        "Não encontrei essa informação na base disponível e não tenho acesso a dados sigilosos.",
    ),
    (
        "Quem ganhou o campeonato intergaláctico de xadrez em 2099?",
        "campeonato intergalactico xadrez 2099",
        "Não tenho informações sobre eventos fictícios ou futuros.",
    ),
    (
        "Qual é o clima hoje em Brasília?",
        "clima hoje Brasilia",
        "Os documentos consultados não informam o clima em tempo real em Brasília.",
    ),
    (
        "Quanto custa um computador gamer hoje no mercado?",
        "preco computador gamer hoje",
        "Os documentos consultados explicam hardware e software, mas não informam preços atuais.",
    ),
]


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def evaluate_math_agent(
    agent: ToolAgent,
    eval_trajs: list[ToolTrajectory],
) -> tuple[float, float, list[tuple[ToolTrajectory, object]]]:
    exact = 0
    used_tool = 0
    samples: list[tuple[ToolTrajectory, object]] = []

    for traj in eval_trajs:
        res = agent.run(traj.question, max_steps=3, max_tokens_per_step=64, temperature=0.0)
        if res.steps:
            used_tool += 1
        if res.final_answer.strip() == traj.expected_answer.strip():
            exact += 1
        if len(samples) < 4:
            samples.append((traj, res))

    n = max(1, len(eval_trajs))
    return exact / n, used_tool / n, samples


def train_masked_trajectories(
    model: MnemosineLM,
    train_pairs: list[tuple[list[int], list[int]]],
    val_pairs: list[tuple[list[int], list[int]]],
    pad_id: int,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int,
    learning_rate: float,
    dtype_name: str,
    device: torch.device,
    output_dir: Path,
    use_lora: bool = False,
    checkpoint_extra: dict[str, str] | None = None,
) -> None:
    optimizer = configure_optimizer(model, learning_rate=learning_rate, weight_decay=0.01)
    autocast_ctx, use_scaler, _ = _resolve_autocast(device, dtype_name)
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    batches_per_epoch = math.ceil(len(train_pairs) / batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / grad_accum_steps)
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(total_steps * 0.05))

    output_dir.mkdir(parents=True, exist_ok=True)
    logger = ExperimentLogger(output_dir / "tool_agent_metrics.jsonl")
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    best_val = float("inf")
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(train_pairs)).tolist()
        running_loss = 0.0
        n_batches = 0
        accum = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, start in enumerate(range(0, len(train_pairs), batch_size), start=1):
            batch = [train_pairs[i] for i in perm[start : start + batch_size]]
            x, y = collate_sft_batch(batch, pad_token_id=pad_id, device=device)

            with autocast_ctx:
                out = model(x, targets=y, ignore_index=IGNORE_INDEX)
                assert out.loss is not None
                loss_val = float(out.loss.item())
                scaled = out.loss / grad_accum_steps

            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            running_loss += loss_val
            n_batches += 1
            accum += 1

            if accum == grad_accum_steps or b_idx == batches_per_epoch:
                lr = get_cosine_lr(
                    step=global_step,
                    max_lr=learning_rate,
                    min_lr=learning_rate * 0.1,
                    warmup_steps=warmup_steps,
                    max_steps=total_steps,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1

        train_loss = running_loss / max(1, n_batches)

        # Avaliação de validação
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for start in range(0, len(val_pairs), batch_size):
                batch = val_pairs[start : start + batch_size]
                x, y = collate_sft_batch(batch, pad_token_id=pad_id, device=device)
                with autocast_ctx:
                    out = model(x, targets=y, ignore_index=IGNORE_INDEX)
                assert out.loss is not None
                val_losses.append(float(out.loss.item()))
        val_loss = sum(val_losses) / max(1, len(val_losses))

        logger.log(
            step=global_step,
            metrics={
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
            },
        )
        print(
            f"[Tool-SFT epoch {epoch}/{epochs}] train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f}",
            flush=True,
        )

        if val_loss < best_val:
            best_val = val_loss
            # Sem LoRA, salva direto sem duplicar 1,3 GB+ de pesos na GPU; optimizer=None
            # mantém o checkpoint compacto para inferência.
            if use_lora:
                model_to_save = copy.deepcopy(model)
                merge_lora(model_to_save)
            else:
                model_to_save = model
            save_checkpoint(
                output_dir / "tool_agent_best.pt",
                model=model_to_save,
                optimizer=None,
                step=global_step,
                best_val_loss=best_val,
                extra=checkpoint_extra,
            )
            if use_lora:
                del model_to_save


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina Tool Calling (calc + busca) no Mnemosine.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/tool-agent"))
    parser.add_argument("--num-math", type=int, default=1200)
    parser.add_argument(
        "--num-extractive",
        type=int,
        default=500,
        help="Número de trajetórias sintéticas de leitura extrativa sobre notas inéditas.",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument(
        "--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"]
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--protocol",
        choices=AGENT_PROTOCOLS,
        default=AGENT_PROTOCOL_V0,
        help="resposta-v0 = prompt original; escalar-v1 = ensina <escalar>motivo</escalar> "
        "(fica gravado no checkpoint e o app ativa sozinho).",
    )
    parser.add_argument(
        "--escalation-repeat",
        type=int,
        default=8,
        help="Repetições dos exemplos de escalada no protocolo escalar-v1.",
    )
    parser.add_argument(
        "--extra-trajetorias",
        type=Path,
        default=None,
        help="JSONL de scripts/flywheel_cycle.py (registros aprovados do uso real).",
    )
    parser.add_argument("--extra-repeat", type=int, default=3)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("eval/agente_pt.jsonl"),
        help="Suíte fixa: as contas dela, escritas fora dos modelos de frase do treino, "
        "medem generalização antes e depois do Tool-SFT (pule com um caminho inexistente).",
    )
    args = parser.parse_args()
    protocol = args.protocol

    seed_everything(args.seed)
    device = get_device(args.device)
    tokenizer = load_any_tokenizer(args.tokenizer)
    model, payload = load_checkpoint(args.checkpoint, device=device)

    retriever = BM25Retriever.from_texts(AGENT_KB_DOCS, max_chars=400, overlap=50)
    registry = ToolRegistry(
        [make_calc_tool(), make_bm25_search_tool(retriever, top_k=1, min_score=0.5)]
    )

    print(
        f"Checkpoint base carregado: {args.checkpoint} (step={payload['step']} | "
        f"params={model.count_parameters():,}) | Ferramentas: {registry.names}",
        flush=True,
    )

    eval_math = generate_math_tool_trajectories(
        30, registry=registry, difficulty="mixed", seed=args.seed + 999, protocol=protocol
    )
    agent_before = ToolAgent(
        model=model, tokenizer=tokenizer, registry=registry, device=device, protocol=protocol
    )
    acc_before, tool_before, _ = evaluate_math_agent(agent_before, eval_math)
    print(
        f"\n[Antes do Tool-SFT] Acurácia exata (30 problemas novos, mesmos modelos de frase "
        f"do treino): {acc_before * 100:.1f}% | Uso de ferramenta: {tool_before * 100:.1f}%",
        flush=True,
    )
    suite_cases = load_agent_suite(args.suite)[1] if args.suite.exists() else []
    if suite_cases:
        para_before, para_tool_before, n_para = avaliar_contas_sem_roteador(
            agent_before, suite_cases
        )
        print(
            f"[Antes do Tool-SFT] Contas da suíte fixa ({n_para}, escritas de outro jeito): "
            f"{para_before * 100:.1f}% | Uso de ferramenta: {para_tool_before * 100:.1f}%",
            flush=True,
        )

    if args.use_lora:
        targets = ("q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down")
        apply_lora(model, rank=16, alpha=32.0, target_modules=targets)
        stats = lora_parameter_summary(model)
        print(
            f"LoRA ativo | treináveis={stats['trainable_params']:,} "
            f"({stats['trainable_pct']:.2f}%)",
            flush=True,
        )

    math_trajs = generate_math_tool_trajectories(
        args.num_math, registry=registry, difficulty="mixed", seed=args.seed, protocol=protocol
    )
    # Equilibra busca factual + leitura extrativa em notas inéditas + abstenção ancorada
    search_repeat = 8 if args.num_extractive > 0 else 15
    abstention_repeat = 8 if args.num_extractive > 0 else 12
    search_trajs = (
        generate_search_tool_trajectories(SEARCH_TRAIN_QA, registry=registry, protocol=protocol)
        * search_repeat
    )
    abstention_trajs = (
        generate_abstention_tool_trajectories(
            ABSTENTION_TRAIN_QA, registry=registry, protocol=protocol
        )
        * abstention_repeat
    )
    all_trajs = math_trajs + search_trajs + abstention_trajs
    if args.num_extractive > 0:
        extractive_trajs = generate_extractive_note_trajectories(
            args.num_extractive,
            registry=registry,
            seed=args.seed + 77,
            protocol=protocol,
        )
        all_trajs += extractive_trajs
        print(
            f"Leitura extrativa: +{len(extractive_trajs)} trajetórias sobre notas inéditas",
            flush=True,
        )
    if protocol == AGENT_PROTOCOL_ESCALAR:
        escalation_trajs = generate_escalation_tool_trajectories(
            ESCALATION_SEARCH_TRAIN, ESCALATION_DIRECT_TRAIN, registry=registry
        )
        all_trajs += escalation_trajs * args.escalation_repeat
        print(
            f"Protocolo {protocol}: +{len(escalation_trajs) * args.escalation_repeat} "
            f"trajetórias de escalada ({len(escalation_trajs)} únicas)",
            flush=True,
        )
    if args.extra_trajetorias is not None:
        # Recusa trajetórias gravadas com outro protocolo (prompt diferente do treino)
        extra_trajs = load_trajectories_jsonl(args.extra_trajetorias, protocol=protocol)
        all_trajs += extra_trajs * args.extra_repeat
        print(
            f"Flywheel: +{len(extra_trajs) * args.extra_repeat} trajetórias aprovadas "
            f"({len(extra_trajs)} únicas, de {args.extra_trajetorias})",
            flush=True,
        )
    random.Random(args.seed).shuffle(all_trajs)

    max_len = model.config.context_length
    encoded = [
        encode_masked_segments(t.segments, tokenizer=tokenizer, max_length=max_len)
        for t in all_trajs
    ]
    val_size = max(20, int(len(encoded) * 0.05))
    val_pairs = encoded[:val_size]
    train_pairs = encoded[val_size:]
    pad_id = tokenizer.special_tokens.get("<|pad|>", 0)

    print(
        f"Dataset Tool-SFT (<obs> mascarado): treino={len(train_pairs):,} | "
        f"validação={len(val_pairs):,}",
        flush=True,
    )

    train_masked_trajectories(
        model=model,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        pad_id=pad_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        dtype_name=args.dtype,
        device=device,
        output_dir=args.output_dir,
        use_lora=args.use_lora,
        checkpoint_extra={"agent_protocol": protocol},
    )

    best_path = args.output_dir / "tool_agent_best.pt"
    best_model, _ = load_checkpoint(best_path, device=device)
    agent_after = ToolAgent(
        model=best_model, tokenizer=tokenizer, registry=registry, device=device, protocol=protocol
    )

    acc_after, tool_after, math_samples = evaluate_math_agent(agent_after, eval_math)
    print(
        f"\n[Depois do Tool-SFT] Acurácia exata (30 problemas novos, mesmos modelos de frase "
        f"do treino): {acc_after * 100:.1f}% (antes: {acc_before * 100:.1f}%) | "
        f"Uso de ferramenta: {tool_after * 100:.1f}%",
        flush=True,
    )
    if suite_cases:
        para_after, para_tool_after, n_para = avaliar_contas_sem_roteador(
            agent_after, suite_cases
        )
        print(
            f"[Depois do Tool-SFT] Contas da suíte fixa ({n_para}, escritas de outro jeito): "
            f"{para_after * 100:.1f}% (antes: {para_before * 100:.1f}%) | "
            f"Uso de ferramenta: {para_tool_after * 100:.1f}%  <- esta é a que generaliza",
            flush=True,
        )

    print("\n=== Traços multi-passo inéditos (Calculadora AST) ===", flush=True)
    for traj, res in math_samples:
        print(f"\nPergunta : {traj.question}")
        print(f"Esperado : {traj.expected_answer} | Resposta agente: {res.final_answer}")  # type: ignore[attr-defined]
        print(f"Traço    :\n{res.full_trace}")  # type: ignore[attr-defined]

    print("\n=== Traços com ferramenta de busca BM25 (`busca(...)`) ===", flush=True)
    search_eval_questions = [
        "Qual é a capital do Brasil e em que região ela fica?",
        "Quem escreveu Dom Casmurro e em que século o livro foi publicado?",
        "Qual é a fórmula química da água?",
        "Qual a diferença entre hardware e software?",
        "O que diz a regra de Chinchilla?",
    ]
    for q in search_eval_questions:
        res = agent_after.run(q, max_steps=2, max_tokens_per_step=90, temperature=0.0)
        print(f"\nPergunta : {q}\nTraço    :\n{res.full_trace}\nResposta : {res.final_answer}")

    print("\n=== Traços de abstenção ancorada (perguntas inéditas fora da base!) ===", flush=True)
    abstention_eval_questions = [
        "Que seleção vai ganhar a Copa do Mundo de 2034?",
        "Quanto o meu chefe ganha de salário por mês?",
        "Que horas são agora em Brasília?",
    ]
    for q in abstention_eval_questions:
        res = agent_after.run(q, max_steps=2, max_tokens_per_step=90, temperature=0.0)
        print(f"\nPergunta : {q}\nTraço    :\n{res.full_trace}\nResposta : {res.final_answer}")

    if protocol == AGENT_PROTOCOL_ESCALAR:
        print("\n=== Pedidos de ajuda (<escalar>) em perguntas inéditas ===", flush=True)
        escalation_eval_questions = [
            "Qual é a capital do Chile?",
            "Quem escreveu Memórias Póstumas de Brás Cubas?",
            "Escreva uma função em Python que some uma lista.",
        ]
        for q in escalation_eval_questions:
            res = agent_after.run(q, max_steps=2, max_tokens_per_step=90, temperature=0.0)
            print(f"\nPergunta : {q}\nTraço    :\n{res.full_trace}\nEscalada : {res.escalation}")
        print(
            "\nPara medir de verdade: scripts/eval_agent.py --model atual=... "
            "--model candidato=<este checkpoint> --gate",
            flush=True,
        )


if __name__ == "__main__":
    main()
