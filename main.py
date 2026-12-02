"""
Trabalho Prático: Evolução de um agente inteligente no Atari (Freeway)
Fundamentos de Inteligência Artificial, UniSenac Pelotas

Ciclo: POPULAÇÃO -> AVALIAÇÃO -> FITNESS -> SELEÇÃO -> MUTAÇÃO -> NOVA GERAÇÃO

Neuroevolução: os pesos de uma rede neural 128 -> 16 -> 3 são o "DNA" do
indivíduo. Não há backpropagation, DQN ou Q-Learning: a rede melhora apenas
por POPULAÇÃO -> AVALIAÇÃO -> FITNESS -> SELEÇÃO -> ELITISMO -> MUTAÇÃO.

Uso rápido:
    python main.py                          # experimento B (padrão do enunciado)
    python main.py --experimento todos      # experimentos A, B e C + comparação
    python main.py --populacao 4 --geracoes 2   # teste rápido
    python main.py --explorar               # demonstra a interface do ambiente
    python main.py --testar                 # verifica os operadores evolutivos
    python main.py --reproduzir resultados/B/melhor_agente.npz   # assistir o campeão
"""

import argparse
import copy
import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import ale_py
import gymnasium as gym
import matplotlib

matplotlib.use("Agg")  # gera PNG sem precisar de janela
import matplotlib.pyplot as plt
import numpy as np

gym.register_envs(ale_py)

# ---------------------------------------------------------
# CONFIGURAÇÕES (valores iniciais sugeridos no enunciado)
# ---------------------------------------------------------

ENV_ID = "ALE/Freeway-v5"

TAMANHO_POPULACAO = 20
NUM_GERACOES = 30
NUM_ENTRADAS = 128      # a RAM do Atari tem 128 bytes
NUM_OCULTOS = 16
NUM_ACOES = 3           # 0 = NOOP, 1 = UP, 2 = DOWN

TAXA_MUTACAO = 0.10
INTENSIDADE_MUTACAO = 0.20
NUM_ELITE = 2
TAMANHO_TORNEIO = 3     # usado na seleção por torneio
SEED_AVALIACAO = 42     # todos os indivíduos jogam a mesma partida (comparação justa)

EXPERIMENTOS = {
    #      taxa,  intensidade
    "A": (0.01, 0.05),  # pouca alteração entre pais e filhos
    "B": (0.10, 0.20),  # configuração intermediária
    "C": (0.40, 0.50),  # grande diversidade, risco de destruir boas soluções
}

RESULTADOS = Path(__file__).resolve().parent / "resultados"


# ---------------------------------------------------------
# AMBIENTE
# ---------------------------------------------------------

def criar_ambiente(render_mode=None):
    """Cria o Freeway com observação pela RAM (vetor de 128 inteiros 0..255)."""
    return gym.make(ENV_ID, obs_type="ram", render_mode=render_mode)


def explorar_ambiente(passos=5):
    """Demonstra a interface Gymnasium/ALE do Freeway (python main.py --explorar)."""
    # CRIAR o ambiente: gym.make com obs_type="ram"
    env = criar_ambiente()

    # REINICIAR: reset() devolve (estado, info). A seed torna a partida reprodutível.
    estado, info = env.reset(seed=SEED_AVALIACAO)

    # FORMATO DO ESTADO: vetor numpy com os 128 bytes da RAM (uint8, 0..255).
    print("Espaço de observação:", env.observation_space)
    print("Estado inicial: shape", estado.shape, "| dtype", estado.dtype,
          "| primeiros 10 bytes", estado[:10])

    # ESPAÇO DE AÇÕES: Discrete(3) -> 0 = NOOP, 1 = UP, 2 = DOWN
    print("Espaço de ações:", env.action_space,
          "| significados:", env.unwrapped.get_action_meanings())

    # EXECUTAR UMA AÇÃO: env.step(acao) devolve 5 valores
    #   estado     -> nova RAM após a ação
    #   reward     -> recompensa deste passo (Freeway: 1 quando a galinha chega ao topo, senão 0)
    #   terminated -> True quando o JOGO acabou por regra própria (no Freeway, o relógio de ~2:16 zera)
    #   truncated  -> True quando o episódio é CORTADO por limite externo (ex.: max_episode_steps)
    #   info       -> dicionário extra (vidas, nº do frame, ...)
    for passo in range(passos):
        estado, reward, terminated, truncated, info = env.step(1)  # 1 = UP
        print(f"passo {passo}: reward={reward} terminated={terminated} truncated={truncated} info={info}")

    # FIM DO EPISÓDIO e ACUMULAÇÃO: o episódio termina quando terminated OU truncated;
    # a recompensa total é a soma dos rewards de todos os passos.
    estado, _ = env.reset(seed=SEED_AVALIACAO)
    total, passos_ep, terminou = 0.0, 0, False
    while not terminou:
        estado, reward, terminated, truncated, info = env.step(1)
        total += reward
        passos_ep += 1
        terminou = terminated or truncated
    print(f"Episódio 'sempre UP': {passos_ep} passos, recompensa acumulada = {total}")
    env.close()


# ---------------------------------------------------------
# AGENTE / INDIVÍDUO
# ---------------------------------------------------------

class Agente:
    """Um indivíduo: uma rede 128 -> 16 (tanh) -> 3 (argmax).

    W1, b1, W2 e b2 são os parâmetros evoluídos (o "DNA").
    """

    def __init__(self):
        # Cada indivíduo começa com parâmetros aleatórios próprios.
        self.W1 = np.random.randn(NUM_ENTRADAS, NUM_OCULTOS)
        self.b1 = np.random.randn(NUM_OCULTOS)
        self.W2 = np.random.randn(NUM_OCULTOS, NUM_ACOES)
        self.b2 = np.random.randn(NUM_ACOES)
        self.fitness = 0.0

    def agir(self, estado):
        """AÇÃO: recebe o estado (RAM) e devolve 0, 1 ou 2."""
        estado = estado.astype(np.float32) / 255.0          # normaliza 0..255 -> 0..1
        oculto = np.tanh(estado @ self.W1 + self.b1)
        saida = oculto @ self.W2 + self.b2                   # 3 "notas", uma por ação
        return int(np.argmax(saida))                         # a maior nota vence

    # --- utilidades para salvar / carregar / enviar aos processos ---
    def pesos(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    @classmethod
    def de_pesos(cls, pesos):
        agente = cls.__new__(cls)
        for nome in ("W1", "b1", "W2", "b2"):
            setattr(agente, nome, np.array(pesos[nome], dtype=np.float64))
        agente.fitness = 0.0
        return agente

    def salvar(self, caminho):
        np.savez(caminho, **self.pesos())

    @classmethod
    def carregar(cls, caminho):
        return cls.de_pesos(np.load(caminho))


class AgenteAleatorio:
    """Baseline: escolhe ações ao acaso, sem estratégia."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def agir(self, estado):
        return int(self.rng.integers(NUM_ACOES))


class AgenteSempreCima:
    """Referência extra: aperta UP o tempo todo (política trivial)."""

    def agir(self, estado):
        return 1


# ---------------------------------------------------------
# AVALIAÇÃO: AGENTE + AMBIENTE + AÇÃO + RECOMPENSA + FITNESS
# ---------------------------------------------------------

def jogar_episodio(agente, seed=SEED_AVALIACAO, ambiente=None, render_mode=None,
                   gravar_quadros=False):
    """Executa UM episódio completo do Freeway e devolve estatísticas."""
    fechar = ambiente is None
    if ambiente is None:
        ambiente = criar_ambiente(render_mode)

    # 1-2. Reiniciar o ambiente e receber o ESTADO inicial (RAM, shape (128,)).
    estado, _info = ambiente.reset(seed=seed)                # [ESTADO RECEBIDO] inicial

    recompensa_total = 0.0
    contagem_acoes = np.zeros(NUM_ACOES, dtype=int)
    quadros = []
    terminou = False

    # 3. Enquanto o episódio não terminar...
    while not terminou:
        acao = agente.agir(estado)                       # [AÇÃO ESCOLHIDA] a) pela rede neural
        contagem_acoes[acao] += 1
        # b-c) executa a ação; recebe novo estado e reward
        # [ESTADO RECEBIDO] + [RECOMPENSA OBTIDA]
        estado, recompensa, terminated, truncated, _info = ambiente.step(acao)
        recompensa_total += recompensa                   # [RECOMPENSA ACUMULADA] d)
        # terminated: o jogo acabou (no Freeway, o relógio de ~2 min zerou)
        # truncated: corte externo por limite de passos
        terminou = terminated or truncated               # [EPISÓDIO ENCERRADO] quando True
        if gravar_quadros:
            quadros.append(ambiente.render())

    # 4. Fechar o ambiente.
    if fechar:
        ambiente.close()

    passos = int(contagem_acoes.sum())
    return {
        "recompensa": float(recompensa_total),
        "passos": passos,
        "noop_pct": 100.0 * contagem_acoes[0] / passos,
        "up_pct": 100.0 * contagem_acoes[1] / passos,
        "down_pct": 100.0 * contagem_acoes[2] / passos,
        "quadros": quadros,
    }


def avaliar(agente, seed=SEED_AVALIACAO):
    """5. Retorna o FITNESS do indivíduo.

    Aqui fitness = soma das recompensas do episódio (= nº de travessias).
    A recompensa é o sinal do ambiente a cada passo; o fitness é o número
    que o algoritmo evolutivo usa para comparar indivíduos.
    """
    return jogar_episodio(agente, seed)["recompensa"]


# Avaliação em paralelo: cada processo mantém o próprio ambiente.
_AMBIENTE_PROCESSO = None


def _avaliar_em_processo(args):
    global _AMBIENTE_PROCESSO
    pesos, seed = args
    if _AMBIENTE_PROCESSO is None:
        _AMBIENTE_PROCESSO = criar_ambiente()
    resultado = jogar_episodio(Agente.de_pesos(pesos), seed, ambiente=_AMBIENTE_PROCESSO)
    resultado.pop("quadros")
    return resultado


def avaliar_populacao(populacao, pool, seed=SEED_AVALIACAO):
    """Avalia TODOS os indivíduos da geração e grava o fitness de cada um."""
    tarefas = [(agente.pesos(), seed) for agente in populacao]
    if pool is None:
        resultados = [_avaliar_em_processo(t) for t in tarefas]
    else:
        resultados = pool.map(_avaliar_em_processo, tarefas)
    for agente, resultado in zip(populacao, resultados):
        agente.fitness = resultado["recompensa"]
    return resultados


# ---------------------------------------------------------
# OPERADORES EVOLUTIVOS
# ---------------------------------------------------------

def criar_populacao(tamanho=TAMANHO_POPULACAO):
    """INDIVÍDUO + POPULAÇÃO: `tamanho` agentes, cada um com pesos aleatórios próprios."""
    return [Agente() for _ in range(tamanho)]


def selecionar(populacao, k=TAMANHO_TORNEIO):
    """SELEÇÃO POR TORNEIO.

    Sorteia k indivíduos ao acaso e devolve o de maior fitness.
    Por quê torneio? Dá preferência aos melhores (pressão seletiva ajustável
    por k), mas ainda permite que indivíduos medianos tenham filhos, o que
    preserva diversidade. Também não depende da escala do fitness (funciona
    mesmo quando quase todos têm fitness 0 no início).
    """
    competidores = np.random.choice(len(populacao), size=k, replace=False)
    vencedor = max(competidores, key=lambda i: populacao[i].fitness)
    return populacao[vencedor]


def mutar(agente, taxa=TAXA_MUTACAO, intensidade=INTENSIDADE_MUTACAO):
    """MUTAÇÃO + EXPLORAÇÃO.

    Cada peso/bias de W1, b1, W2, b2 tem probabilidade `taxa` de ser alterado;
    quando alterado, recebe um ruído gaussiano N(0, intensidade).
    """
    for nome in ("W1", "b1", "W2", "b2"):
        pesos = getattr(agente, nome)
        mascara = np.random.random(pesos.shape) < taxa             # quais pesos mudam
        ruido = np.random.normal(0.0, intensidade, pesos.shape)    # quanto mudam
        pesos += mascara * ruido
    agente.fitness = 0.0
    return agente


def nova_geracao(populacao, num_elite=NUM_ELITE, taxa=TAXA_MUTACAO,
                 intensidade=INTENSIDADE_MUTACAO):
    """ELITISMO + REPRODUÇÃO + MUTAÇÃO -> exatamente len(populacao) agentes."""
    ordenada = sorted(populacao, key=lambda a: a.fitness, reverse=True)

    # Etapa 5 - Aplicar elitismo: os melhores passam intactos (cópias, sem mutação)
    nova = [copy.deepcopy(a) for a in ordenada[:num_elite]]

    # Etapa 8 - Formar nova geração: repete até completar o tamanho da população
    while len(nova) < len(populacao):
        pai = selecionar(populacao)                    # Etapa 4 - Selecionar (torneio)
        filho = copy.deepcopy(pai)                     # Etapa 6 - Reproduzir (cópia independente)
        nova.append(mutar(filho, taxa, intensidade))   # Etapa 7 - Mutar o filho
    return nova


# ---------------------------------------------------------
# REGISTRO: CSV + GRÁFICOS
# ---------------------------------------------------------

def salvar_csv(linhas, caminho):
    with open(caminho, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def grafico_evolucao(historico, caminho, titulo, baseline=None):
    g = [h["geracao"] for h in historico]
    plt.figure(figsize=(8, 4.5))
    plt.plot(g, [h["melhor"] for h in historico], "o-", label="Melhor", color="#1f77b4")
    plt.plot(g, [h["media"] for h in historico], "s-", label="Média", color="#ff7f0e")
    plt.fill_between(g, [h["pior"] for h in historico], [h["melhor"] for h in historico],
                     alpha=0.12, color="#1f77b4", label="Faixa pior–melhor")
    if baseline is not None:
        plt.axhline(baseline, ls="--", color="gray", label=f"Aleatório ({baseline:.0f})")
    plt.xlabel("Geração")
    plt.ylabel("Fitness (travessias no episódio)")
    plt.title(titulo)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def grafico_comparativo(historicos, caminho):
    cores = {"A": "#2ca02c", "B": "#1f77b4", "C": "#d62728"}
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for nome, hist in historicos.items():
        taxa, intens = EXPERIMENTOS[nome]
        rotulo = f"{nome} (taxa {taxa:.0%}, int. {intens})"
        g = [h["geracao"] for h in hist]
        eixos[0].plot(g, [h["melhor"] for h in hist], "o-", ms=3, color=cores[nome], label=rotulo)
        eixos[1].plot(g, [h["media"] for h in hist], "o-", ms=3, color=cores[nome], label=rotulo)
    eixos[0].set_title("Melhor fitness por geração")
    eixos[1].set_title("Fitness médio por geração")
    for eixo in eixos:
        eixo.set_xlabel("Geração")
        eixo.grid(alpha=0.3)
        eixo.legend()
    eixos[0].set_ylabel("Fitness (travessias)")
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


# ---------------------------------------------------------
# CICLO EVOLUTIVO
# ---------------------------------------------------------

def evoluir(nome, taxa, intensidade, tamanho, geracoes, num_elite, seed, pool, pasta):
    np.random.seed(seed)   # mesma população inicial para A, B e C (comparação justa)
    pasta.mkdir(parents=True, exist_ok=True)

    # Etapa 1 - Criar população inicial (agentes com pesos aleatórios diferentes)
    populacao = criar_populacao(tamanho)
    historico, diagnostico = [], []
    melhor_agente, melhor_fitness = None, -np.inf
    inicio = time.time()

    # Etapa 9 - Repetir o ciclo durante várias gerações
    for geracao in range(geracoes):
        # Etapa 2 - Avaliar indivíduos (cada agente joga um episódio no Freeway)
        # Etapa 3 - Calcular fitness (soma das recompensas -> agente.fitness)
        resultados = avaliar_populacao(populacao, pool)
        for i, r in enumerate(resultados):
            diagnostico.append({"geracao": geracao, "individuo": i, "fitness": r["recompensa"],
                                "noop_pct": round(r["noop_pct"], 1), "up_pct": round(r["up_pct"], 1),
                                "down_pct": round(r["down_pct"], 1)})

        valores = [a.fitness for a in populacao]
        campeao = max(populacao, key=lambda a: a.fitness)
        if campeao.fitness > melhor_fitness:
            melhor_fitness = campeao.fitness
            melhor_agente = copy.deepcopy(campeao)

        linha = {
            "geracao": geracao,
            "melhor": float(np.max(valores)),
            "media": round(float(np.mean(valores)), 3),
            "pior": float(np.min(valores)),
            "desvio": round(float(np.std(valores)), 3),
            "up_pct_medio": round(float(np.mean([r["up_pct"] for r in resultados])), 1),
        }
        historico.append(linha)
        print(f"[{nome}] Geração {geracao:03d} | Melhor: {linha['melhor']:5.1f} | "
              f"Média: {linha['media']:6.2f} | Pior: {linha['pior']:5.1f} | "
              f"UP médio: {linha['up_pct_medio']:4.1f}%", flush=True)

        # Etapas 4 a 8 - Selecionar, elitismo, reproduzir, mutar, formar nova geração
        # (ver nova_geracao)
        if geracao < geracoes - 1:
            populacao = nova_geracao(populacao, num_elite, taxa, intensidade)

    salvar_csv(historico, pasta / "fitness.csv")
    salvar_csv(diagnostico, pasta / "diagnostico.csv")
    melhor_agente.salvar(pasta / "melhor_agente.npz")
    print(f"[{nome}] concluído em {time.time() - inicio:.0f}s | melhor fitness: {melhor_fitness}")
    return historico, melhor_agente


def comparar_com_baseline(agente, seeds):
    """Joga o campeão, o agente aleatório e o 'sempre UP' nas mesmas sementes."""
    linhas = []
    for seed in seeds:
        linhas.append({
            "seed": seed,
            "evoluido": jogar_episodio(agente, seed)["recompensa"],
            "aleatorio": jogar_episodio(AgenteAleatorio(seed), seed)["recompensa"],
            "sempre_up": jogar_episodio(AgenteSempreCima(), seed)["recompensa"],
        })
    return linhas


# ---------------------------------------------------------
# VISUALIZAÇÃO / REPRODUÇÃO DO MELHOR AGENTE
# ---------------------------------------------------------

def visualizar_agente(agente, seed=SEED_AVALIACAO):
    """Abre uma janela do Atari (requer interface gráfica local)."""
    r = jogar_episodio(agente, seed, render_mode="human")
    print(f"Recompensa obtida na visualização: {r['recompensa']}")


def gravar_gif(agente, caminho, seed=SEED_AVALIACAO, passo_quadro=4, max_quadros=None):
    """Grava a partida do agente em GIF (funciona sem janela, ex.: Colab)."""
    import imageio.v2 as imageio
    r = jogar_episodio(agente, seed, render_mode="rgb_array", gravar_quadros=True)
    quadros = r["quadros"][::passo_quadro]
    if max_quadros:
        quadros = quadros[:max_quadros]
    imageio.mimsave(caminho, quadros, duration=1 / 15, loop=0)
    print(f"GIF salvo em {caminho} | recompensa do episódio: {r['recompensa']}")


# ---------------------------------------------------------
# VERIFICAÇÕES (python main.py --testar)
# ---------------------------------------------------------

def testar_operadores():
    """Confere, sem jogar o Freeway, as regras do enunciado."""
    np.random.seed(123)

    # Reprodução: mutar o filho NÃO pode alterar o pai.
    pai = Agente()
    copia_pai = {k: v.copy() for k, v in pai.pesos().items()}
    filho = mutar(copy.deepcopy(pai), taxa=1.0, intensidade=1.0)
    for nome in ("W1", "b1", "W2", "b2"):
        assert np.array_equal(getattr(pai, nome), copia_pai[nome]), f"pai alterado em {nome}"
        assert getattr(filho, nome) is not getattr(pai, nome), "filho compartilha array com o pai"
    assert not np.array_equal(filho.W1, pai.W1), "mutação não alterou o filho"
    print("OK reprodução: deepcopy + mutação altera o filho e mantém o pai intacto")

    # Mutação: a taxa controla a fração de pesos alterados.
    for taxa in (0.01, 0.10, 0.40):
        a = Agente()
        antes = a.W1.copy()
        mutar(a, taxa=taxa, intensidade=0.2)
        fracao = float(np.mean(a.W1 != antes))
        print(f"OK mutação: taxa {taxa:.0%} -> {fracao:.1%} dos pesos de W1 alterados")

    # População: indivíduos diferentes.
    pop = criar_populacao(TAMANHO_POPULACAO)
    assert len(pop) == TAMANHO_POPULACAO
    assert not np.array_equal(pop[0].W1, pop[1].W1)
    print(f"OK população: {len(pop)} indivíduos com pesos diferentes")

    # Elitismo + tamanho da nova geração.
    for i, a in enumerate(pop):
        a.fitness = float(i)
    melhores = sorted(pop, key=lambda a: a.fitness, reverse=True)[:NUM_ELITE]
    nova = nova_geracao(pop)
    assert len(nova) == TAMANHO_POPULACAO
    for elite_nova, elite_antiga in zip(nova[:NUM_ELITE], melhores):
        assert np.array_equal(elite_nova.W1, elite_antiga.W1) and elite_nova is not elite_antiga
    print(f"OK elitismo: os {NUM_ELITE} melhores passaram sem mutação; nova geração com {len(nova)}")

    # Seleção: o pior nunca vence um torneio.
    vencedores = [selecionar(pop).fitness for _ in range(2000)]
    assert min(vencedores) > 0
    print(f"OK seleção: fitness médio dos pais {np.mean(vencedores):.1f} "
          f"(média da população {np.mean([a.fitness for a in pop]):.1f})")


# ---------------------------------------------------------
# PROGRAMA PRINCIPAL
# ---------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description="Neuroevolução no Atari Freeway")
    p.add_argument("--experimento", choices=["A", "B", "C", "todos"], default="B")
    p.add_argument("--populacao", type=int, default=TAMANHO_POPULACAO)
    p.add_argument("--geracoes", type=int, default=NUM_GERACOES)
    p.add_argument("--elite", type=int, default=NUM_ELITE)
    p.add_argument("--seed", type=int, default=0, help="semente da população inicial")
    p.add_argument("--processos", type=int, default=os.cpu_count() or 1,
                   help="processos para avaliar em paralelo (1 = sem paralelismo)")
    p.add_argument("--visualizar", action="store_true", help="abre o campeão numa janela ao final")
    p.add_argument("--gif", action="store_true", help="grava um GIF do campeão ao final")
    p.add_argument("--testar", action="store_true",
                   help="apenas verifica reprodução, mutação, elitismo e seleção")
    p.add_argument("--explorar", action="store_true",
                   help="apenas demonstra reset/estado/ações/step do ambiente")
    p.add_argument("--reproduzir", metavar="ARQUIVO.npz",
                   help="apenas carrega um agente salvo e o executa (com janela ou --gif)")
    if argv is None and "ipykernel" in sys.modules:   # Jupyter/Colab
        args, _ = p.parse_known_args()
    else:
        args = p.parse_args(argv)

    if args.testar:
        testar_operadores()
        return

    if args.explorar:
        explorar_ambiente()
        return

    # --- Modo reprodução: carregar e assistir um agente salvo ---
    if args.reproduzir:
        agente = Agente.carregar(args.reproduzir)
        if args.gif:
            gravar_gif(agente, Path(args.reproduzir).with_suffix(".gif"))
        else:
            visualizar_agente(agente)
        return

    if not (1 <= args.elite < args.populacao):
        p.error("elite deve ser >= 1 e menor que a população")

    # --- Baseline: agente aleatório ANTES da evolução ---
    print("Baseline: agente aleatório na partida de avaliação...")
    baseline = jogar_episodio(AgenteAleatorio(SEED_AVALIACAO))["recompensa"]
    print(f"Agente aleatório: {baseline:.0f} travessias\n")

    nomes = list(EXPERIMENTOS) if args.experimento == "todos" else [args.experimento]
    pool = Pool(args.processos) if args.processos > 1 else None
    historicos, resumo = {}, []
    seeds_teste = list(range(100, 110))   # partidas NUNCA vistas no treino

    try:
        for nome in nomes:
            taxa, intensidade = EXPERIMENTOS[nome]
            pasta = RESULTADOS / nome
            print(f"=== Experimento {nome} | taxa {taxa:.0%} | intensidade {intensidade} ===")
            hist, campeao = evoluir(nome, taxa, intensidade, args.populacao, args.geracoes,
                                    args.elite, args.seed, pool, pasta)
            historicos[nome] = hist
            grafico_evolucao(hist, pasta / "fitness.png",
                             f"Experimento {nome}: taxa {taxa:.0%}, intensidade {intensidade}",
                             baseline)

            comparacao = comparar_com_baseline(campeao, seeds_teste)
            salvar_csv(comparacao, pasta / "comparacao.csv")
            media = {k: float(np.mean([c[k] for c in comparacao]))
                     for k in ("evoluido", "aleatorio", "sempre_up")}
            print(f"[{nome}] Em 10 partidas novas -> evoluído {media['evoluido']:.1f} | "
                  f"aleatório {media['aleatorio']:.1f} | sempre UP {media['sempre_up']:.1f}\n")

            primeira_10 = next((h["geracao"] for h in hist if h["melhor"] >= 10), None)
            resumo.append({
                "experimento": nome, "taxa": taxa, "intensidade": intensidade,
                "melhor_final": hist[-1]["melhor"], "media_final": hist[-1]["media"],
                "media_ger0": hist[0]["media"],
                "melhor_global": max(h["melhor"] for h in hist),
                "geracao_melhor_atingido": next(h["geracao"] for h in hist
                                                if h["melhor"] == max(x["melhor"] for x in hist)),
                "primeira_geracao_melhor>=10": primeira_10,
                "teste_evoluido_media": round(media["evoluido"], 2),
                "teste_aleatorio_media": round(media["aleatorio"], 2),
                "teste_sempre_up_media": round(media["sempre_up"], 2),
                "baseline_aleatorio_seed42": baseline,
            })
            if args.gif:
                gravar_gif(campeao, pasta / "melhor_agente.gif")
            if args.visualizar:
                visualizar_agente(campeao)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    salvar_csv(resumo, RESULTADOS / f"resumo_{args.experimento}.csv")
    if len(historicos) > 1:
        grafico_comparativo(historicos, RESULTADOS / "comparacao_experimentos.png")
    # Os entregáveis mínimos (resultados/fitness.csv e .png) vêm do experimento B
    if "B" in historicos:
        import shutil
        shutil.copy(RESULTADOS / "B" / "fitness.csv", RESULTADOS / "fitness.csv")
        shutil.copy(RESULTADOS / "B" / "fitness.png", RESULTADOS / "fitness.png")
    with open(RESULTADOS / "configuracao.json", "w", encoding="utf-8") as f:
        json.dump({"ambiente": ENV_ID, "observacao": "ram (128)", "rede": "128-16-3",
                   **vars(args), "num_elite": args.elite, "selecao": f"torneio k={TAMANHO_TORNEIO}",
                   "seed_avaliacao": SEED_AVALIACAO}, f, indent=2, ensure_ascii=False)
    print(json.dumps(resumo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
