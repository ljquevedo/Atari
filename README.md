# Evolução de um agente inteligente no Atari: Neuroevolução no Freeway

**UniSenac Pelotas · Fundamentos de Inteligência Artificial · Prof. Pablo De Chiaro Rosa · 2026/2**

Um agente aprende a jogar **Freeway** (atravessar a galinha pela rodovia) **sem backpropagation, sem DQN e sem Q-Learning**. Os pesos de uma pequena rede neural são o "DNA" de cada indivíduo, e eles melhoram só por evolução:

```
POPULAÇÃO → AVALIAÇÃO → FITNESS → SELEÇÃO → MUTAÇÃO → NOVA GERAÇÃO
```

Nenhuma linha do código calcula gradiente: a rede só é usada para **decidir** (`Agente.agir`), e os pesos só mudam em `mutar`.

---

## 1. Como executar

Requer Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

| Comando | O que faz |
|---|---|
| `python main.py --testar` | Verifica (sem jogar) que mutar o filho **não altera o pai**, que a taxa controla a fração de pesos alterados, o elitismo e a seleção |
| `python main.py --explorar` | Demonstra a interface do ambiente: reset, formato do estado, espaço de ações, `env.step`, reward/terminated/truncated |
| `python main.py` | Roda o **experimento B** (configuração padrão do enunciado) |
| `python main.py --experimento todos` | Roda **A, B e C** e gera o gráfico comparativo (cerca de 10 min em 4 núcleos) |
| `python main.py --experimento todos --gif` | Idem, e grava um GIF do campeão de cada experimento |
| `python main.py --populacao 4 --geracoes 2` | Teste rápido |
| `python main.py --reproduzir resultados/B/melhor_agente.npz` | Carrega o melhor agente salvo e o mostra jogando numa janela |
| `python main.py --reproduzir resultados/B/melhor_agente.npz --gif` | Idem, mas grava um GIF (serve no Colab, sem janela) |

Outras opções: `--elite N`, `--seed N` (semente da população inicial), `--processos N` (avaliação em paralelo; `1` desliga), `--visualizar` (abre o campeão numa janela ao final do treino). Nada precisa ser alterado no código.

**Colab/Jupyter:** `%pip install "gymnasium[atari]" ale-py numpy matplotlib imageio` e depois `%run main.py --experimento todos --gif`. Não use `--visualizar` no Colab (precisa de janela); use `--gif`.

---

## 2. Configuração usada

| Item | Valor |
|---|---|
| Ambiente | `ALE/Freeway-v5` (Gymnasium + ale-py 0.12) |
| Observação | **RAM do Atari**: vetor de 128 inteiros (0 a 255), normalizado para 0 a 1 |
| Ações | `Discrete(3)`: 0 = NOOP, 1 = UP, 2 = DOWN |
| Rede (indivíduo) | 128 → 16 (tanh) → 3, ação = `argmax` das 3 saídas. 2.115 parâmetros (W1, b1, W2, b2) |
| Tamanho da população | 20 |
| Número de gerações | 30 |
| Seleção | **Torneio com k = 3** |
| Elitismo | 2 melhores copiados sem mutação |
| Reprodução | Cópia independente do pai (`copy.deepcopy`), sem crossover |
| Mutação | Cada peso tem probabilidade **taxa** de mudar; a mudança é ruído gaussiano N(0, **intensidade**) |
| Fitness | Soma das recompensas do episódio (= número de travessias) |
| Partida de avaliação | Todos os indivíduos jogam a mesma partida (`seed=42`), para comparar todos nas mesmas condições |
| População inicial | `--seed 0`, igual para A, B e C, para que só a mutação mude entre os experimentos |

Mantivemos os valores sugeridos no enunciado (20 indivíduos, 30 gerações, elite 2). Um episódio do Freeway tem 2.048 passos e leva cerca de 0,9 s; com 20 × 30 = 600 episódios por experimento, os três rodam em cerca de 10 minutos, o que permite repetir os testes durante o trabalho.

---

## 3. Fluxo obrigatório da evolução: onde cada etapa está no código

O código tem um comentário `# Etapa N` em cada ponto.

| # | Etapa | Resultado esperado | Onde está (`main.py`) |
|---|---|---|---|
| 1 | Criar população inicial | Vários agentes com pesos diferentes | `criar_populacao()` (l. 267), chamada em `evoluir` (l. 377) |
| 2 | Avaliar indivíduos | Cada agente joga um episódio no Freeway | `avaliar_populacao()` (l. 386) → `jogar_episodio()` (l. 183) |
| 3 | Calcular fitness | Registrar o desempenho de cada indivíduo | `avaliar()` (l. 227) e `agente.fitness = ...` (l. 259) |
| 4 | Selecionar | Escolher indivíduos de melhor desempenho | `selecionar()`, torneio (l. 272), usado na l. 311 |
| 5 | Aplicar elitismo | Preservar diretamente os melhores | `nova_geracao()` (l. 307) |
| 6 | Reproduzir | Criar filhos a partir dos selecionados | `copy.deepcopy(pai)` (l. 312); `--testar` comprova que o pai não é alterado |
| 7 | Mutar | Modificar parte dos pesos dos filhos | `mutar()` (l. 286), aplicada na l. 313 |
| 8 | Formar nova geração | Completar o tamanho da população | laço `while` em `nova_geracao()` (l. 309) |
| 9 | Repetir | Executar o ciclo por várias gerações | `for geracao in range(geracoes)` (l. 383) |

### Pontos para apontar na defesa (agente ↔ ambiente)

Dentro de `jogar_episodio()`, os pontos estão marcados com comentários entre colchetes:

| Marcação | Linha | Código |
|---|---|---|
| `[ESTADO RECEBIDO]` | 191 e 203 | `estado, _info = ambiente.reset(seed=seed)` e o `estado` devolvido por `ambiente.step(acao)` |
| `[AÇÃO ESCOLHIDA]` | 200 | `acao = agente.agir(estado)` |
| `[RECOMPENSA OBTIDA]` | 203 a 204 | `recompensa` devolvida por `ambiente.step(acao)` |
| `[RECOMPENSA ACUMULADA]` | 205 | `recompensa_total += recompensa` |
| `[EPISÓDIO ENCERRADO]` | 208 | `terminou = terminated or truncated` |

> Os números de linha valem para esta versão do `main.py`. Se o arquivo for editado, procure pelos comentários `# Etapa` e pelos marcadores entre colchetes.

---

## 4. Entendendo o ambiente (Gymnasium/ALE)

Tudo isso aparece em `explorar_ambiente()` (l. 77), executável com `python main.py --explorar`:

- **Criar:** `gym.make("ALE/Freeway-v5", obs_type="ram")` em `criar_ambiente()` (l. 72).
- **Reiniciar:** `estado, info = env.reset(seed=...)` começa uma partida nova e devolve o estado inicial.
- **Formato do estado:** `Box(0, 255, (128,), uint8)`, ou seja, os 128 bytes da memória RAM do Atari (posição da galinha, dos carros, placar, relógio...). Por isso a rede tem **128 entradas**.
- **Espaço de ações:** `env.action_space` → `Discrete(3)`, com significados `['NOOP', 'UP', 'DOWN']`. Por isso a rede tem **3 saídas**; o `argmax` escolhe a saída de maior valor como ação.
- **Executar ação:** `estado, reward, terminated, truncated, info = env.step(acao)`.
  - `reward`: recompensa daquele passo. No Freeway vale **1** quando a galinha chega ao topo e **0** nos demais passos.
  - `terminated`: o jogo acabou pelas próprias regras (no Freeway, o relógio de cerca de 2 min 16 s zera, o que dá **2.048 passos**).
  - `truncated`: o episódio foi cortado por um limite externo (ex.: número máximo de passos).
- **Fim do episódio e acumulação:** o laço roda enquanto `not (terminated or truncated)` e soma cada `reward` em `recompensa_total`.

### O indivíduo: a rede neural (template parte 1)

```
128 valores da RAM  →  16 neurônios (tanh)  →  3 saídas  →  argmax  →  NOOP / UP / DOWN
```

- **Por que 128 entradas?** Porque o estado do Freeway em modo RAM é exatamente a memória do Atari: 128 bytes. Cada byte vira uma entrada (dividido por 255 para ficar entre 0 e 1).
- **Por que 3 saídas?** Porque há 3 ações possíveis (`Discrete(3)`): cada saída é uma "nota" para NOOP, UP e DOWN.
- **O que é o `argmax`?** Devolve o **índice** da maior saída. Se as notas forem `[0,3, 1,7, -0,2]`, o `argmax` é 1, e o agente aperta UP. A decisão é determinística: o mesmo estado sempre gera a mesma ação.
- **Onde ficam os parâmetros evoluídos?** Nos atributos de cada objeto `Agente`: `W1` (128×16 = 2.048), `b1` (16), `W2` (16×3 = 48) e `b2` (3), um total de **2.115 números**. Esse é o DNA: `mutar()` altera esses arrays, `copy.deepcopy` copia esses arrays, e `melhor_agente.npz` salva esses arrays. Nenhum gradiente é calculado.

---

## 5. Conceitos obrigatórios no código

| Conceito | Como aparece no código |
|---|---|
| **Agente** | `class Agente` (l. 121): recebe o estado em `agir(estado)` e devolve uma ação |
| **Ambiente** | `criar_ambiente()` (l. 72): cria; `reset` e `step` em `jogar_episodio()` |
| **Ação** | `agir()` (l. 135): `argmax` das 3 saídas da rede → 0 NOOP, 1 UP, 2 DOWN |
| **Recompensa** | `recompensa` devolvida por `env.step`, acumulada em `recompensa_total` (l. 205) |
| **Fitness** | `avaliar()` (l. 227): transforma o episódio em um número usado pela seleção |
| **Indivíduo** | Um objeto `Agente`, com **seus próprios** `W1, b1, W2, b2` |
| **População** | Lista de `Agente` criada por `criar_populacao()` (l. 267) |
| **Geração** | Uma volta do `for geracao` em `evoluir()` (l. 383): avaliar → selecionar → nova população |
| **Seleção** | `selecionar()` (l. 272): torneio de 3, vence o maior fitness |
| **Elitismo** | `nova_geracao()` (l. 307): os 2 melhores são copiados **sem** `mutar` |
| **Mutação** | `mutar()` (l. 286): `mascara` (usa a **taxa**) × `ruido` (usa a **intensidade**) |
| **Exploração** | Pesos iniciais aleatórios (`np.random.randn` no `Agente`) e o ruído da mutação |
| **Convergência** | Colunas `melhor` e `media` de `fitness.csv` e o gráfico `fitness.png` |

### Recompensa ≠ fitness

A **recompensa** é o sinal que o **ambiente** devolve a cada passo (`0` ou `1` no Freeway); ela existe mesmo sem algoritmo evolutivo. O **fitness** é a nota que o **algoritmo evolutivo** dá ao indivíduo inteiro, depois do episódio, para compará-lo com os outros. Aqui escolhemos fitness = soma das recompensas, mas poderia ser outra coisa (ex.: média de vários episódios, ou bônus pela altura alcançada pela galinha) sem mudar nada no ambiente.

### Por que seleção por torneio?

Sorteamos 3 indivíduos e o de maior fitness vira pai. Os melhores têm muito mais chance de reproduzir (pressão seletiva), mas um indivíduo mediano ainda pode vencer um torneio, o que mantém diversidade. Além disso, o torneio só compara "quem é maior", então funciona mesmo quando o fitness tem empates ou muitos zeros (como na geração 0). O pior indivíduo da população nunca vence um torneio.

---

## 6. Resultados

Todos os números abaixo vêm de `resultados/` (execução `python main.py --experimento todos --gif`, `--seed 0`).

### Baseline: agente aleatório

O agente que escolhe ações ao acaso fez **0 travessias** na partida de avaliação e **0 em todas as 10 partidas de teste**. Como UP e DOWN têm a mesma chance, a galinha fica oscilando perto da calçada. Como referência extra, um agente que só aperta UP faz **21 travessias** em todas as partidas.

### Comparação dos três experimentos

| Experimento | Taxa | Intensidade | Média ger. 0 | Média final (ger. 29) | Média ger. 20–29 | Melhor fitness (geração em que surgiu) | Pior médio ger. 20–29 | Teste: 10 partidas novas (média) |
|---|---|---|---|---|---|---|---|---|
| **A** | 1% | 0,05 | 6,30 | 24,50 | **24,86** | 27 (ger. 4) | **21,7** | 23,2 |
| **B** | 10% | 0,20 | 6,30 | 23,50 | 23,75 | **28** (ger. 14) | 20,4 | 23,3 |
| **C** | 40% | 0,50 | 6,30 | 21,65 | 21,38 | 27 (ger. 9) | 11,6 | **24,7** |
| Aleatório | n/a | n/a | n/a | n/a | n/a | 0 | n/a | 0,0 |
| Sempre UP | n/a | n/a | n/a | n/a | n/a | 21 | n/a | 21,0 |

![Comparação dos experimentos](resultados/comparacao_experimentos.png)

### Experimento B (configuração padrão): melhor e média por geração

![Fitness do experimento B](resultados/fitness.png)

Os gráficos de cada experimento estão em `resultados/A/fitness.png`, `resultados/B/fitness.png` e `resultados/C/fitness.png`. O GIF do campeão de cada um está em `resultados/<X>/melhor_agente.gif`.

### Interpretação

- **O processo evolutivo funcionou.** Em todos os experimentos, a média da população subiu de **6,3** (geração 0, pesos aleatórios) para **21 a 25** em poucas gerações. Na geração 0, a população usava UP em 41% dos passos; após a evolução, em 90% a 99%. A evolução "descobriu" que subir é o que dá pontos, e os melhores aprenderam também a esperar (NOOP) em alguns momentos para evitar carros, passando das 21 travessias do "sempre UP".
- **A (mutação fraca):** quase só explora o que já existe. A média ficou alta e estável (24,9) e a população é homogênea (pior indivíduo cerca de 22), porque os filhos são quase cópias dos pais. Em compensação, o melhor parou em 27 já na geração 4 e **não melhorou mais**: pouca novidade é gerada.
- **B (intermediária):** foi a única que encontrou um indivíduo com **28** (geração 14), equilibrando preservação e novidade. A média ficou um pouco abaixo de A.
- **C (mutação forte):** a média é a mais baixa e a mais instável (21,4, desvio cerca de 3,8) e aparecem filhos muito ruins (pior médio 11,6, com indivíduos com 0 a 9 travessias), porque a mutação forte **destrói** boas soluções. O melhor só se mantém graças ao elitismo.
- **Generalização:** o fitness foi medido sempre na mesma partida (seed 42). Em 10 partidas nunca vistas, os campeões fizeram de 23,2 a 24,7 travessias, menos que os 27 a 28 do treino (parte do comportamento é ajustado à partida de treino), mas **sempre acima do aleatório (0) e, na média, do "sempre UP" (21)**. Curiosamente, o campeão de C generalizou melhor: com mutação forte, sobrevive quem é robusto a perturbações. Com uma única execução por experimento, não dá para afirmar que isso se repete; seriam necessárias várias sementes.

---

## 7. Exploração e convergência

**De onde vem a exploração?** De duas fontes: (1) a **população inicial aleatória** (`np.random.randn` em cada `Agente`): na geração 0, os 20 agentes vão de 0 a 23 travessias, comportamentos totalmente diferentes; (2) a **mutação**, que cria pesos novos a cada geração. A seleção e o elitismo fazem o oposto, a **explotação** do que já funciona.

**E se a mutação for quase zero?** Os filhos viram cópias dos pais, a população perde diversidade e o algoritmo para de encontrar soluções novas. É o que se vê em A: convergiu rápido e estagnou em 27 desde a geração 4. Com mutação exatamente zero, a partir da geração 1 o algoritmo só faria copiar os melhores da população inicial.

**E se a mutação alterar agressivamente quase todos os pesos?** Cada filho vira quase um indivíduo aleatório novo, e as boas soluções dos pais são destruídas. É o que se vê em C: média menor e oscilando, e filhos com 0 travessias mesmo na geração 15. Sem elitismo, o melhor poderia até se perder.

**Houve convergência?** Sim. Evidência em `resultados/*/fitness.csv`:
- o **melhor** fitness ficou constante nas últimas gerações: A em 27 desde a geração 4, B em 28 desde a 14, C em 27 desde a 9;
- a **média** parou de subir: a média das gerações 10 a 19 e a das gerações 20 a 29 são praticamente iguais (A 24,79 → 24,86; B 23,74 → 23,75; C 21,58 → 21,38).

O processo se **estabilizou** por volta da geração 5 a 15. Estabilizar não quer dizer que a solução é ótima: é um ótimo local em torno de "subir quase sempre e às vezes esperar".

**Sem elitismo**, o melhor indivíduo de uma geração poderia não reaparecer na seguinte (todo filho sofre mutação), e a curva do "melhor" poderia cair. Com elitismo, a curva do melhor **nunca desce**, como se vê nos gráficos.

---

## 8. Respostas às perguntas da defesa

1. **O que é o agente e qual estado ele recebe?** Um objeto `Agente`, uma rede 128→16→3. Recebe a RAM do Atari (128 bytes) e devolve a ação pelo `argmax` das 3 saídas.
2. **Ação × recompensa × fitness?** Ação é a decisão do agente a cada passo (NOOP/UP/DOWN). Recompensa é o sinal do ambiente após cada ação (1 por travessia). Fitness é a nota do indivíduo no episódio inteiro, usada pela seleção (aqui, a soma das recompensas).
3. **Indivíduo, população e geração no código?** Indivíduo = um `Agente` com seus `W1, b1, W2, b2`. População = lista de 20 `Agente` (`criar_populacao`). Geração = uma volta do `for geracao` em `evoluir`.
4. **Seleção?** Torneio de 3 (`selecionar`). Dá preferência aos maiores fitness, mantém diversidade e funciona com empates e zeros (seção 5).
5. **Sem elitismo?** O melhor poderia ser perdido pela mutação e o "melhor da geração" poderia piorar. Com mutação forte (C), isso seria frequente.
6. **Taxa e intensidade?** A taxa define **quantos** pesos mudam (probabilidade por peso); a intensidade define **quanto** cada um muda (desvio do ruído). Juntas, controlam o quanto o filho se parece com o pai (A: quase igual; C: muito diferente).
7. **Onde ocorre exploração?** Nos pesos aleatórios da população inicial e no ruído de `mutar()`.
8. **Convergência?** Sim: melhor constante e média estável nas últimas 15 a 25 gerações (seção 7, `fitness.csv`).
9. **Superou o aleatório?** Sim: o aleatório faz 0 travessias, contra 27 a 28 dos campeões na partida de treino e 23 a 25 em 10 partidas novas (`resultados/*/comparacao.csv`). Também supera a política trivial "sempre UP" (21).
10. **O que mudaríamos para melhorar?** (a) Avaliar cada indivíduo em 3 a 5 partidas diferentes e usar a média como fitness, para evitar ajustar-se a uma única partida; (b) um fitness mais informativo, por exemplo um bônus pela altura máxima da galinha (lida da RAM), para diferenciar indivíduos com 0 travessias; (c) mutação adaptativa (forte no início, fraca no fim) ou crossover; (d) mais gerações ou população maior; (e) repetir cada experimento com várias sementes para conclusões estatísticas.

---

## 9. Arquivos

```
Trabalho2_Freeway/
├── main.py                     # todo o código
├── README.md                   # este documento
├── requirements.txt
├── treino_log.txt              # saída do console da execução registrada
└── resultados/
    ├── fitness.csv             # experimento B: melhor, média, pior por geração (entrega mínima)
    ├── fitness.png             # experimento B: gráfico melhor × média (entrega mínima)
    ├── comparacao_experimentos.png
    ├── resumo_todos.csv        # tabela resumo de A, B e C
    ├── configuracao.json       # parâmetros usados
    └── A/, B/, C/
        ├── fitness.csv         # geracao, melhor, media, pior, desvio, up_pct_medio
        ├── fitness.png
        ├── diagnostico.csv     # fitness e % de NOOP/UP/DOWN de cada indivíduo em cada geração
        ├── comparacao.csv      # evoluído × aleatório × sempre UP em 10 partidas novas
        ├── melhor_agente.npz   # pesos do campeão (carregar com --reproduzir)
        └── melhor_agente.gif   # partida do campeão
```
