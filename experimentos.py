"""Experimentos de previsão do conceito final a partir do conteúdo perdido por faltas.

Experimento 1: texto bruto do conteúdo perdido (AULA.CONTEUDO), em todas as disciplinas.
Experimento 2: perda proporcional por tópico da ementa (FICHA.DSC_PROGRAMA), em GSI001 a GSI020.
Experimento 3: técnicas de balanceamento aplicadas ao Experimento 1 ou 2, à escolha do usuário.

Execução: python experimentos.py
Os dados são lidos de DATA/ e os resultados são salvos em RESULTADOS/AAAA-MM-DD_N/.
"""
import csv
import inspect
import time
import traceback
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
PASTA_RAIZ = Path(__file__).resolve().parent
PASTA_DADOS = PASTA_RAIZ / "DATA"
PASTA_RESULTADOS = PASTA_RAIZ / "RESULTADOS"

SEMENTE = 42
PARTES_TESTE = 5  # 1/5 dos discentes vai para o teste (20%)
PARTES_VALIDACAO = 4  # 1/4 do restante vai para a validação (20%); sobram 60% para o treino
MINIMO_CLASSES = 2

CONCEITOS = ["A", "B", "C", "D", "E"]
DISCIPLINAS_GSI = [f"GSI{numero:03d}" for numero in range(1, 21)]
VETORIZADORES = ["Bag-of-Words", "TF-IDF"]
CLASSIFICADORES = ["LDA", "SVM", "KNN", "MLP", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]
TECNICAS_BALANCEAMENTO = ["nenhuma", "pesos", "subamostragem", "sobreamostragem", "smote"]
CONJUNTOS_AVALIACAO = ["validacao", "teste"]

# O texto dos CSVs está em maiúsculas e sem acento; o vetorizador o normaliza para
# minúsculas sem acento, por isso a lista também está nesse formato.
STOPWORDS_PORTUGUES = sorted(set("""
a ao aos aquela aquelas aquele aqueles aquilo as ate com como da das de dela delas dele deles depois
do dos e ela elas ele eles em entre era eram essa essas esse esses esta estas este estes eu foi foram
ha isso isto ja la lhe lhes mais mas me mesma mesmas mesmo mesmos meu meus minha minhas muito na nao
nas nem no nos nossa nossas nosso nossos num numa o os ou para pela pelas pelo pelos por qual quando
que quem sao se sem ser seu seus so sua suas tambem te tem tu tua tuas teu teus um uma umas uns voce
voces vos
""".split()) | {"prova", "provas", "avaliacao", "avaliacoes", "pratica", "praticas", "exercicio", "exercicios"})  # termos que não indicam o conteúdo da aula

# Importância por permutação: cada palavra é embaralhada no teste e mede-se a queda do F1.
REPETICOES_IMPORTANCIA = 5
TOTAL_PALAVRAS_IMPORTANTES = 10
TAMANHO_LOTE_PREVISAO = 5000

CAMPOS_RESULTADO = [
    "experimento", "experimento_base", "disciplina", "vetorizador", "classificador",
    "tecnica_balanceamento", "conjunto", "status", "detalhe", "n_treino", "n_avaliado", "n_classes",
    "acuracia", "precisao_macro", "recall_macro", "f1_macro",
    "precisao_ponderada", "recall_ponderado", "f1_ponderado",
] + [f"{metrica}_{conceito}" for conceito in CONCEITOS for metrica in ("precisao", "recall", "f1", "suporte")] + [
    "tempo_segundos", "tempo_importancia_segundos", "top10_palavras_macro",
] + [f"top10_palavras_{conceito}" for conceito in CONCEITOS] + [
    f"mc_real_{real}_previsto_{previsto}" for real in CONCEITOS for previsto in CONCEITOS
]


class TecnicaNaoAplicavel(Exception):
    """A combinação de classificador e técnica não existe ou não pode ser aplicada aos dados."""


# ---------------------------------------------------------------------------
# Leitura dos dados
# ---------------------------------------------------------------------------
def ler_tabela(nome_tabela):
    """Lê um CSV da pasta DATA, aceitando arquivos em UTF-8 ou Latin-1."""
    caminho = PASTA_DADOS / f"EXPORTA_{nome_tabela}.csv"
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
    try:
        caminho.read_bytes().decode("utf-8")
        codificacao = "utf-8-sig"
    except UnicodeDecodeError:
        codificacao = "latin-1"
    tabela = pd.read_csv(caminho, sep=";", encoding=codificacao, dtype=str, keep_default_na=False)
    tabela.columns = [coluna.strip() for coluna in tabela.columns]
    return tabela


def carregar_dados():
    print("Carregando os dados...")
    dados = {nome: ler_tabela(nome) for nome in ["AULA", "CONTEUDOS", "FALTA", "FICHA", "RESULTADO", "TURMA"]}
    dados["AULA"]["QUANTIDADE_AULAS"] = dados["AULA"]["QUANTIDADE_AULAS"].astype(int)
    dados["FALTA"]["QUANTIDADE_FALTAS"] = dados["FALTA"]["QUANTIDADE_FALTAS"].astype(int)
    return dados


# ---------------------------------------------------------------------------
# Preparação das instâncias
# ---------------------------------------------------------------------------
def calcular_conceito(medias):
    return pd.cut(medias, [-np.inf, 40, 60, 75, 90, np.inf], right=False, labels=["E", "D", "C", "B", "A"]).astype(str)


def montar_instancias(dados):
    """Monta uma linha por (ID_TURMA, ID_MATRICULA), com conceito e total de faltas."""
    instancias = dados["RESULTADO"].copy()
    instancias["MEDIA_FINAL"] = pd.to_numeric(instancias["MEDIA_FINAL"], errors="coerce")
    instancias["NUM_FALTAS"] = pd.to_numeric(instancias["NUM_FALTAS"], errors="coerce")
    total_inicial = len(instancias)
    instancias = instancias[instancias["MEDIA_FINAL"].notna()].copy()
    print(f"Instâncias sem MEDIA_FINAL excluídas: {total_inicial - len(instancias)}")
    instancias["CONCEITO"] = calcular_conceito(instancias["MEDIA_FINAL"])
    instancias = instancias.merge(dados["TURMA"][["ID_TURMA", "COD_DISC"]], on="ID_TURMA")

    registros_falta = (dados["FALTA"].groupby(["ID_TURMA", "ID_MATRICULA"])["QUANTIDADE_FALTAS"]
                       .agg(REGISTROS_FALTA="size", SOMA_FALTAS="sum").reset_index())
    instancias = instancias.merge(registros_falta, on=["ID_TURMA", "ID_MATRICULA"], how="left")
    instancias["REGISTROS_FALTA"] = instancias["REGISTROS_FALTA"].fillna(0).astype(int)
    instancias["TOTAL_FALTAS"] = instancias["NUM_FALTAS"].fillna(instancias["SOMA_FALTAS"]).fillna(0)
    return instancias


def excluir_conteudo_desconhecido(instancias, sem_conteudo):
    """Sem conteúdo perdido só é válido quando o discente realmente não faltou."""
    faltou_ou_desconhecido = (instancias["REGISTROS_FALTA"] > 0) | ~(instancias["NUM_FALTAS"] == 0)
    excluir = sem_conteudo & faltou_ou_desconhecido
    print(f"Instâncias com faltas e conteúdo perdido desconhecido excluídas: {int(excluir.sum())}")
    return instancias[~excluir].reset_index(drop=True)


def preparar_experimento_1(dados):
    """Concatena em CONTEUDO_PERDIDO o texto de cada aula perdida pelo discente."""
    instancias = montar_instancias(dados)
    aulas = dados["AULA"][["ID_TURMA", "DT_AULA", "TIPO_AULA_ITEM", "CONTEUDO"]].copy()
    aulas["CONTEUDO"] = aulas["CONTEUDO"].str.strip()
    aulas = aulas[~aulas["CONTEUDO"].isin(["", "#NOME?"])]
    faltas = dados["FALTA"].merge(aulas, on=["ID_TURMA", "DT_AULA", "TIPO_AULA_ITEM"])
    documentos = (faltas.groupby(["ID_TURMA", "ID_MATRICULA"])["CONTEUDO"].agg(" ".join)
                  .rename("CONTEUDO_PERDIDO").reset_index())
    instancias = instancias.merge(documentos, on=["ID_TURMA", "ID_MATRICULA"], how="left")
    instancias["CONTEUDO_PERDIDO"] = instancias["CONTEUDO_PERDIDO"].fillna("")
    instancias = excluir_conteudo_desconhecido(instancias, instancias["CONTEUDO_PERDIDO"] == "")
    return {"experimento": 1, "instancias": instancias}


def calcular_perda_por_topico(dados, turmas):
    """Perda do tópico = faltas nas aulas do tópico / total de aulas do tópico na turma.

    Aulas e faltas são somadas por data, pois CONTEUDOS não informa TIPO_AULA_ITEM. Em datas
    com mais de um tópico, ambas são divididas igualmente entre eles.
    """
    topicos = (dados["CONTEUDOS"][["IDT_TURMA", "DTA_AULA", "COD_DISCIPLINA", "IDT_AULA"]].drop_duplicates()
               .rename(columns={"IDT_TURMA": "ID_TURMA", "DTA_AULA": "DT_AULA"}))
    topicos = topicos[topicos["ID_TURMA"].isin(turmas)].copy()
    topicos["TOPICOS_NA_DATA"] = topicos.groupby(["ID_TURMA", "DT_AULA"])["IDT_AULA"].transform("nunique")

    aulas = dados["AULA"][dados["AULA"]["ID_TURMA"].isin(turmas)]
    aulas = aulas.groupby(["ID_TURMA", "DT_AULA"])["QUANTIDADE_AULAS"].sum().rename("AULAS").reset_index()
    faltas = dados["FALTA"][dados["FALTA"]["ID_TURMA"].isin(turmas)]
    faltas = (faltas.groupby(["ID_TURMA", "ID_MATRICULA", "DT_AULA"])["QUANTIDADE_FALTAS"].sum()
              .rename("FALTAS").reset_index())

    aulas_por_topico = topicos.merge(aulas, on=["ID_TURMA", "DT_AULA"])
    aulas_por_topico["AULAS_TOPICO"] = aulas_por_topico["AULAS"] / aulas_por_topico["TOPICOS_NA_DATA"]
    aulas_por_topico = (aulas_por_topico.groupby(["ID_TURMA", "COD_DISCIPLINA", "IDT_AULA"])["AULAS_TOPICO"]
                        .sum().reset_index())

    faltas_por_topico = faltas.merge(topicos, on=["ID_TURMA", "DT_AULA"])
    faltas_por_topico["FALTAS_TOPICO"] = faltas_por_topico["FALTAS"] / faltas_por_topico["TOPICOS_NA_DATA"]
    faltas_por_topico = (faltas_por_topico.groupby(["ID_TURMA", "ID_MATRICULA", "COD_DISCIPLINA", "IDT_AULA"])
                         ["FALTAS_TOPICO"].sum().reset_index())

    perdas = faltas_por_topico.merge(aulas_por_topico, on=["ID_TURMA", "COD_DISCIPLINA", "IDT_AULA"])
    perdas["PERDA"] = perdas["FALTAS_TOPICO"] / perdas["AULAS_TOPICO"]
    return perdas


def preparar_experimento_2(dados):
    """Calcula a perda de cada discente em cada tópico das disciplinas GSI001 a GSI020."""
    instancias = montar_instancias(dados)
    instancias = instancias[instancias["COD_DISC"].isin(DISCIPLINAS_GSI)].copy()
    perdas = calcular_perda_por_topico(dados, set(instancias["ID_TURMA"]))
    pares_com_perda = perdas[["ID_TURMA", "ID_MATRICULA"]].drop_duplicates().assign(TEM_PERDA=True)
    instancias = instancias.merge(pares_com_perda, on=["ID_TURMA", "ID_MATRICULA"], how="left")
    instancias = excluir_conteudo_desconhecido(instancias, instancias["TEM_PERDA"].isna())
    return {"experimento": 2, "instancias": instancias, "perdas": perdas, "ficha": dados["FICHA"]}


def preparar_experimento(dados, numero_experimento):
    print(f"Preparando as instâncias do Experimento {numero_experimento}...")
    if numero_experimento == 1:
        contexto = preparar_experimento_1(dados)
    else:
        contexto = preparar_experimento_2(dados)
    print(f"Instâncias utilizadas: {len(contexto['instancias'])}")
    return contexto


# ---------------------------------------------------------------------------
# Divisão e vetorização
# ---------------------------------------------------------------------------
def dividir_dados(conceitos, discentes):
    """Divide em 60/20/20 com estratificação, sem repetir o discente entre os conjuntos."""
    indices = np.arange(len(conceitos))
    if discentes.nunique() < PARTES_TESTE or conceitos.nunique() < MINIMO_CLASSES:
        return None
    try:
        divisor_teste = StratifiedGroupKFold(n_splits=PARTES_TESTE, shuffle=True, random_state=SEMENTE)
        resto, teste = next(divisor_teste.split(indices, conceitos, discentes))
        if discentes.iloc[resto].nunique() < PARTES_VALIDACAO:
            return None
        divisor_validacao = StratifiedGroupKFold(n_splits=PARTES_VALIDACAO, shuffle=True, random_state=SEMENTE)
        treino_relativo, validacao_relativa = next(divisor_validacao.split(resto, conceitos.iloc[resto], discentes.iloc[resto]))
    except ValueError:  # nenhuma classe tem registros suficientes para estratificar
        return None
    treino, validacao = resto[treino_relativo], resto[validacao_relativa]
    if conceitos.iloc[treino].nunique() < MINIMO_CLASSES:
        return None
    return {"treino": treino, "validacao": validacao, "teste": teste}


def criar_vetorizador(nome_vetorizador):
    parametros = {"lowercase": True, "strip_accents": "unicode", "stop_words": STOPWORDS_PORTUGUES}
    if nome_vetorizador == "TF-IDF":
        return TfidfVectorizer(**parametros)
    return CountVectorizer(**parametros)


def vetorizar_experimento_1(grupo, divisao, nome_vetorizador):
    """Remove stopwords e vetoriza CONTEUDO_PERDIDO, com ajuste somente no treino."""
    vetorizador = criar_vetorizador(nome_vetorizador)
    documentos = grupo["CONTEUDO_PERDIDO"]
    matriz_treino = vetorizador.fit_transform(documentos.iloc[divisao["treino"]])
    matrizes = {
        "treino": matriz_treino.astype(np.float64),
        "validacao": vetorizador.transform(documentos.iloc[divisao["validacao"]]).astype(np.float64),
        "teste": vetorizador.transform(documentos.iloc[divisao["teste"]]).astype(np.float64),
    }
    return matrizes, vetorizador.get_feature_names_out()


def vetorizar_experimento_2(grupo, divisao, nome_vetorizador, contexto, disciplina):
    """Soma os vetores de DSC_PROGRAMA, ponderados pela perda do discente em cada tópico.

    O vetorizador é ajustado na ementa (FICHA), que não contém informação dos discentes.
    """
    ficha = contexto["ficha"]
    ficha = ficha[ficha["COD_DISCIPLINA"] == disciplina].reset_index(drop=True)
    vetorizador = criar_vetorizador(nome_vetorizador)
    vetores_topicos = vetorizador.fit_transform(ficha["DSC_PROGRAMA"])
    posicao_topico = {topico: posicao for posicao, topico in enumerate(ficha["IDT_AULA"])}
    posicao_instancia = {par: posicao for posicao, par in enumerate(zip(grupo["ID_TURMA"], grupo["ID_MATRICULA"]))}

    perdas = contexto["perdas"]
    perdas = perdas[perdas["COD_DISCIPLINA"] == disciplina]
    linhas = [posicao_instancia.get(par, -1) for par in zip(perdas["ID_TURMA"], perdas["ID_MATRICULA"])]
    colunas = perdas["IDT_AULA"].map(posicao_topico).to_numpy()
    selecionadas = np.array(linhas) >= 0
    matriz_perdas = sparse.csr_matrix(
        (perdas["PERDA"].to_numpy()[selecionadas], (np.array(linhas)[selecionadas], colunas[selecionadas])),
        shape=(len(grupo), len(ficha)),
    )
    matriz = (matriz_perdas @ vetores_topicos).tocsr().astype(np.float64)
    matrizes = {conjunto: matriz[indices] for conjunto, indices in divisao.items()}
    return matrizes, vetorizador.get_feature_names_out()


def vetorizar(contexto, grupo, divisao, nome_vetorizador, disciplina):
    if contexto["experimento"] == 1:
        return vetorizar_experimento_1(grupo, divisao, nome_vetorizador)
    return vetorizar_experimento_2(grupo, divisao, nome_vetorizador, contexto, disciplina)


# ---------------------------------------------------------------------------
# Balanceamento e classificadores
# ---------------------------------------------------------------------------
def aplicar_balanceamento(matriz, rotulos, tecnica):
    """Reamostra somente os dados de treino, depois da vetorização."""
    if tecnica in ("nenhuma", "pesos"):
        return matriz, rotulos
    if tecnica == "subamostragem":
        return RandomUnderSampler(random_state=SEMENTE).fit_resample(matriz, rotulos)
    if tecnica == "sobreamostragem":
        return RandomOverSampler(random_state=SEMENTE).fit_resample(matriz, rotulos)
    menor_classe = pd.Series(rotulos).value_counts().min()
    if menor_classe < 2:
        raise TecnicaNaoAplicavel("SMOTE exige ao menos 2 registros na menor classe")
    return SMOTE(k_neighbors=min(5, menor_classe - 1), random_state=SEMENTE).fit_resample(matriz, rotulos)


def criar_classificador(nome_classificador, rotulos, tecnica):
    """Retorna o modelo e os parâmetros de treino; `pesos` só se aplica onde o modelo permite."""
    usar_pesos = tecnica == "pesos"
    pesos_classe = "balanced" if usar_pesos else None
    parametros_treino = {}
    if nome_classificador == "LDA":
        priores = None
        if usar_pesos:
            total_classes = len(np.unique(rotulos))
            priores = [1 / total_classes] * total_classes
        modelo = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=priores)
    elif nome_classificador == "SVM":
        modelo = SVC(kernel="linear", class_weight=pesos_classe, random_state=SEMENTE)
    elif nome_classificador == "KNN":
        if usar_pesos:
            raise TecnicaNaoAplicavel("KNN não usa pesos de erro por classe no treino")
        modelo = KNeighborsClassifier(n_neighbors=min(5, len(rotulos)))
    elif nome_classificador == "MLP":
        if usar_pesos:
            if "sample_weight" not in inspect.signature(MLPClassifier.fit).parameters:
                raise TecnicaNaoAplicavel("esta versão do scikit-learn não aceita pesos no MLP")
            parametros_treino["sample_weight"] = compute_sample_weight("balanced", rotulos)
        modelo = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=SEMENTE)
    elif nome_classificador == "RandomForest":
        modelo = RandomForestClassifier(n_estimators=200, class_weight=pesos_classe, n_jobs=-1, random_state=SEMENTE)
    elif nome_classificador == "XGBoost":
        if usar_pesos:
            parametros_treino["sample_weight"] = compute_sample_weight("balanced", rotulos)
        modelo = XGBClassifier(n_estimators=200, tree_method="hist", n_jobs=-1, random_state=SEMENTE, verbosity=0)
    elif nome_classificador == "LightGBM":
        modelo = LGBMClassifier(n_estimators=200, class_weight=pesos_classe, n_jobs=-1, random_state=SEMENTE, verbose=-1)
    elif nome_classificador == "CatBoost":
        modelo = CatBoostClassifier(iterations=200, auto_class_weights="Balanced" if usar_pesos else None,
                                    random_seed=SEMENTE, verbose=0, allow_writing_files=False)
    else:
        raise ValueError(f"Classificador desconhecido: {nome_classificador}")
    return modelo, parametros_treino


# ---------------------------------------------------------------------------
# Avaliação e gravação dos resultados
# ---------------------------------------------------------------------------
def calcular_metricas(conceitos_reais, conceitos_previstos, conceitos_da_disciplina):
    """Médias sobre os conceitos existentes na disciplina; a matriz sempre tem 5 x 5."""
    precisao, recall, f1, _ = precision_recall_fscore_support(
        conceitos_reais, conceitos_previstos, labels=conceitos_da_disciplina, average="macro", zero_division=0)
    precisao_ponderada, recall_ponderado, f1_ponderado, _ = precision_recall_fscore_support(
        conceitos_reais, conceitos_previstos, labels=conceitos_da_disciplina, average="weighted", zero_division=0)
    metricas = {
        "n_avaliado": len(conceitos_reais),
        "n_classes": len(conceitos_da_disciplina),
        "acuracia": accuracy_score(conceitos_reais, conceitos_previstos),
        "precisao_macro": precisao,
        "recall_macro": recall,
        "f1_macro": f1,
        "precisao_ponderada": precisao_ponderada,
        "recall_ponderado": recall_ponderado,
        "f1_ponderado": f1_ponderado,
    }
    por_classe = precision_recall_fscore_support(
        conceitos_reais, conceitos_previstos, labels=CONCEITOS, average=None, zero_division=0)
    for posicao, conceito in enumerate(CONCEITOS):
        metricas[f"precisao_{conceito}"] = por_classe[0][posicao]
        metricas[f"recall_{conceito}"] = por_classe[1][posicao]
        metricas[f"f1_{conceito}"] = por_classe[2][posicao]
        metricas[f"suporte_{conceito}"] = int(por_classe[3][posicao])
    matriz = confusion_matrix(conceitos_reais, conceitos_previstos, labels=CONCEITOS)
    for posicao_real, real in enumerate(CONCEITOS):
        for posicao_previsto, previsto in enumerate(CONCEITOS):
            metricas[f"mc_real_{real}_previsto_{previsto}"] = int(matriz[posicao_real, posicao_previsto])
    return metricas


def formatar_valor(valor):
    if isinstance(valor, (float, np.floating)):
        return f"{valor:.6f}".replace(".", ",")
    return valor


def iniciar_arquivo(caminho):
    with open(caminho, "w", newline="", encoding="utf-8-sig") as arquivo:
        csv.writer(arquivo, delimiter=";").writerow(CAMPOS_RESULTADO)


def salvar_linhas(caminho, linhas):
    """Grava a cada modelo, para não perder resultados se a execução for interrompida."""
    with open(caminho, "a", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo, delimiter=";")
        for linha in linhas:
            escritor.writerow([formatar_valor(linha.get(campo, "")) for campo in CAMPOS_RESULTADO])


def criar_pasta_execucao():
    """Cria RESULTADOS/AAAA-MM-DD_N, incrementando N se a pasta já existir."""
    hoje = date.today().isoformat()
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    numero = 1
    while True:
        pasta = PASTA_RESULTADOS / f"{hoje}_{numero}"
        try:
            pasta.mkdir()
            return pasta
        except FileExistsError:
            numero += 1


def caminho_resultado(pasta, numero_experimento):
    return pasta / f"experimento{numero_experimento}_{date.today().isoformat()}.csv"


# ---------------------------------------------------------------------------
# Interpretação: importância das palavras por permutação
# ---------------------------------------------------------------------------
def prever_conceitos(modelo, matriz, codificador, usar_matriz_densa):
    entrada = matriz.toarray() if usar_matriz_densa else matriz
    return codificador.inverse_transform(np.asarray(modelo.predict(entrada)).ravel().astype(int))


def preparar_permutacoes(matriz_teste):
    """Sorteia as permutações e guarda só as linhas em que o valor da palavra muda.

    As demais linhas mantêm a previsão original, o que reduz muito o número de previsões.
    As mesmas permutações servem a todos os modelos de um mesmo vetorizador.
    """
    gerador = np.random.default_rng(SEMENTE)
    por_coluna = matriz_teste.tocsc()
    por_coluna.sum_duplicates()
    total_linhas = por_coluna.shape[0]
    colunas_usadas = np.flatnonzero(np.diff(por_coluna.indptr))
    linhas, palavras, repeticoes, originais, novos = [], [], [], [], []
    for repeticao in range(REPETICOES_IMPORTANCIA):
        ordem = gerador.permutation(total_linhas)
        for coluna in colunas_usadas:
            inicio, fim = por_coluna.indptr[coluna], por_coluna.indptr[coluna + 1]
            valores = np.zeros(total_linhas)
            valores[por_coluna.indices[inicio:fim]] = por_coluna.data[inicio:fim]
            permutados = valores[ordem]
            alteradas = np.flatnonzero(valores != permutados)
            linhas.append(alteradas)
            palavras.append(np.full(len(alteradas), coluna))
            repeticoes.append(np.full(len(alteradas), repeticao))
            originais.append(valores[alteradas])
            novos.append(permutados[alteradas])
    if not linhas:
        vazio = np.array([], dtype=int)
        return {"linhas": vazio, "palavras": vazio, "repeticoes": vazio, "originais": np.array([]), "novos": np.array([])}
    return {"linhas": np.concatenate(linhas), "palavras": np.concatenate(palavras),
            "repeticoes": np.concatenate(repeticoes), "originais": np.concatenate(originais),
            "novos": np.concatenate(novos)}


def calcular_f1_por_classe(acertos, previstos, suporte):
    denominador = previstos + suporte
    return np.divide(2.0 * acertos, denominador, out=np.zeros_like(denominador, dtype=float), where=denominador > 0)


def calcular_importancia(modelo, matriz_teste, conceitos_reais, permutacoes, total_palavras, codificador,
                         usar_matriz_densa, conceitos_da_disciplina):
    """Calcula a queda do F1 em cada um dos 5 conceitos, ao embaralhar cada palavra.

    Devolve as quedas por palavra e conceito, a queda no F1 macro e o efeito da palavra na
    previsão de cada conceito: positivo indica que mais da palavra leva a prever mais o conceito.
    """
    matriz = matriz_teste.tocsr()
    posicao_conceito = {conceito: posicao for posicao, conceito in enumerate(CONCEITOS)}
    converter = np.vectorize(posicao_conceito.get)
    total_conceitos = len(CONCEITOS)
    reais = converter(conceitos_reais)
    previsao_base = converter(prever_conceitos(modelo, matriz, codificador, usar_matriz_densa))

    total_alteracoes = len(permutacoes["linhas"])
    previsao_nova = np.zeros(total_alteracoes, dtype=int)
    for inicio in range(0, total_alteracoes, TAMANHO_LOTE_PREVISAO):
        fim = min(inicio + TAMANHO_LOTE_PREVISAO, total_alteracoes)
        posicoes = np.arange(fim - inicio)
        diferenca = sparse.csr_matrix(
            (permutacoes["novos"][inicio:fim] - permutacoes["originais"][inicio:fim],
             (posicoes, permutacoes["palavras"][inicio:fim])), shape=(fim - inicio, matriz.shape[1]))
        lote = (matriz[permutacoes["linhas"][inicio:fim]] + diferenca).tocsr()
        lote.eliminate_zeros()  # zero explícito e ausente são diferentes para o XGBoost
        previsao_nova[inicio:fim] = converter(prever_conceitos(modelo, lote, codificador, usar_matriz_densa))

    suporte = np.bincount(reais, minlength=total_conceitos)
    acertos_base = np.bincount(reais[previsao_base == reais], minlength=total_conceitos)
    previstos_base = np.bincount(previsao_base, minlength=total_conceitos)
    formato = (total_palavras, REPETICOES_IMPORTANCIA, total_conceitos)
    acertos = np.tile(acertos_base, (total_palavras, REPETICOES_IMPORTANCIA, 1)).astype(float)
    previstos = np.tile(previstos_base, (total_palavras, REPETICOES_IMPORTANCIA, 1)).astype(float)
    efeitos = np.zeros((total_palavras, total_conceitos))

    palavras, repeticoes = permutacoes["palavras"], permutacoes["repeticoes"]
    real_alterado = reais[permutacoes["linhas"]]
    base_alterada = previsao_base[permutacoes["linhas"]]
    np.add.at(previstos, (palavras, repeticoes, previsao_nova), 1)
    np.add.at(previstos, (palavras, repeticoes, base_alterada), -1)
    acertou_novo = previsao_nova == real_alterado
    acertou_base = base_alterada == real_alterado
    np.add.at(acertos, (palavras[acertou_novo], repeticoes[acertou_novo], real_alterado[acertou_novo]), 1)
    np.add.at(acertos, (palavras[acertou_base], repeticoes[acertou_base], real_alterado[acertou_base]), -1)

    # Se a palavra diminuiu com a permutação e a previsão saiu do conceito, a palavra favorece esse conceito.
    sinais = np.sign(permutacoes["originais"] - permutacoes["novos"])
    np.add.at(efeitos, (palavras, base_alterada), sinais)
    np.add.at(efeitos, (palavras, previsao_nova), -sinais)

    f1_base = calcular_f1_por_classe(acertos_base.astype(float), previstos_base.astype(float), suporte.astype(float))
    f1_permutado = calcular_f1_por_classe(acertos, previstos, np.broadcast_to(suporte, formato).astype(float))
    quedas = (f1_base - f1_permutado).mean(axis=1)
    colunas_disciplina = [posicao_conceito[conceito] for conceito in conceitos_da_disciplina]
    quedas_macro = quedas[:, colunas_disciplina].mean(axis=1)
    return quedas, quedas_macro, efeitos


def formatar_palavras(importancias, nomes_palavras, efeitos=None):
    """Lista até 10 palavras com queda positiva, como `palavra[+] 0.0123`."""
    ordem = np.argsort(-importancias, kind="stable")[:TOTAL_PALAVRAS_IMPORTANTES]
    textos = []
    for posicao in ordem:
        if importancias[posicao] <= 0:
            break
        direcao = ""
        if efeitos is not None:
            direcao = "[+]" if efeitos[posicao] > 0 else "[-]" if efeitos[posicao] < 0 else "[=]"
        textos.append(f"{nomes_palavras[posicao]}{direcao} {importancias[posicao]:.4f}")
    return ", ".join(textos) if textos else "nenhuma"


def explicar_modelo(modelo, matriz_teste, conceitos_teste, permutacoes, nomes_palavras, codificador,
                    usar_matriz_densa, conceitos_da_disciplina):
    """Gera as colunas das 10 palavras mais importantes, no geral e para cada conceito."""
    inicio = time.perf_counter()
    try:
        quedas, quedas_macro, efeitos = calcular_importancia(
            modelo, matriz_teste, conceitos_teste, permutacoes, len(nomes_palavras), codificador,
            usar_matriz_densa, conceitos_da_disciplina)
    except Exception as erro:
        return {"top10_palavras_macro": f"erro: {type(erro).__name__}: {erro}"[:300]}
    colunas = {"top10_palavras_macro": formatar_palavras(quedas_macro, nomes_palavras)}
    for posicao, conceito in enumerate(CONCEITOS):
        if conceito in conceitos_da_disciplina:
            colunas[f"top10_palavras_{conceito}"] = formatar_palavras(quedas[:, posicao], nomes_palavras, efeitos[:, posicao])
    colunas["tempo_importancia_segundos"] = float(time.perf_counter() - inicio)
    return colunas


# ---------------------------------------------------------------------------
# Treino
# ---------------------------------------------------------------------------
def treinar_e_avaliar(modelo, parametros_treino, matriz_treino, rotulos_treino, matrizes, conceitos_por_conjunto,
                      conceitos_da_disciplina, usar_matriz_densa=False):
    """Treina um modelo e devolve as métricas de validação e teste, além do codificador dos rótulos."""
    codificador = LabelEncoder()
    rotulos_codificados = codificador.fit_transform(rotulos_treino)
    inicio = time.perf_counter()
    entrada_treino = matriz_treino.toarray() if usar_matriz_densa else matriz_treino
    modelo.fit(entrada_treino, rotulos_codificados, **parametros_treino)
    resultados = {}
    for conjunto in CONJUNTOS_AVALIACAO:
        conceitos_previstos = prever_conceitos(modelo, matrizes[conjunto], codificador, usar_matriz_densa)
        resultados[conjunto] = calcular_metricas(conceitos_por_conjunto[conjunto], conceitos_previstos,
                                                 conceitos_da_disciplina)
    tempo = time.perf_counter() - inicio
    return resultados, tempo, codificador


def linhas_de_resultado(identificacao, resultados, tempo, n_treino):
    return [{**identificacao, **metricas, "conjunto": conjunto, "status": "ok", "n_treino": n_treino,
             "tempo_segundos": float(tempo)} for conjunto, metricas in resultados.items()]


def treinar_linhas_de_base(identificacao, grupo, divisao, conceitos, conceitos_da_disciplina, arquivo):
    """Classe majoritária e regressão logística que usa somente o total de faltas."""
    faltas = sparse.csr_matrix(grupo[["TOTAL_FALTAS"]].to_numpy(dtype=np.float64))
    matrizes = {conjunto: faltas[indices] for conjunto, indices in divisao.items()}
    conceitos_por_conjunto = {conjunto: conceitos[divisao[conjunto]] for conjunto in CONJUNTOS_AVALIACAO}
    modelos = {
        "BASE_CLASSE_MAJORITARIA": DummyClassifier(strategy="most_frequent"),
        "BASE_TOTAL_FALTAS": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEMENTE)),
    }
    for nome, modelo in modelos.items():
        dados_linha = {**identificacao, "vetorizador": "nenhum", "classificador": nome, "tecnica_balanceamento": "nenhuma"}
        resultados, tempo, _ = treinar_e_avaliar(modelo, {}, matrizes["treino"], conceitos[divisao["treino"]], matrizes,
                                                 conceitos_por_conjunto, conceitos_da_disciplina, usar_matriz_densa=True)
        salvar_linhas(arquivo, linhas_de_resultado(dados_linha, resultados, tempo, len(divisao["treino"])))


def executar_disciplina(contexto, disciplina, grupo, tecnicas, arquivo, numero_experimento):
    identificacao = {"experimento": numero_experimento, "experimento_base": contexto["experimento"],
                     "disciplina": disciplina}
    grupo = grupo.reset_index(drop=True)
    divisao = dividir_dados(grupo["CONCEITO"], grupo["ID_MATRICULA"])
    if divisao is None:
        salvar_linhas(arquivo, [{**identificacao, "status": "ignorada", "n_treino": 0,
                                 "detalhe": "poucos discentes ou classes para dividir os dados"}])
        return
    conceitos = grupo["CONCEITO"].to_numpy()
    conceitos_da_disciplina = [conceito for conceito in CONCEITOS if conceito in set(conceitos)]
    conceitos_por_conjunto = {conjunto: conceitos[divisao[conjunto]] for conjunto in CONJUNTOS_AVALIACAO}

    if "nenhuma" in tecnicas:
        treinar_linhas_de_base(identificacao, grupo, divisao, conceitos, conceitos_da_disciplina, arquivo)

    for nome_vetorizador in VETORIZADORES:
        matrizes = None
        erro_vetorizacao = ""
        try:
            matrizes, nomes_palavras = vetorizar(contexto, grupo, divisao, nome_vetorizador, disciplina)
            permutacoes = preparar_permutacoes(matrizes["teste"])
        except ValueError as erro:
            erro_vetorizacao = str(erro)
        for nome_classificador in CLASSIFICADORES:
            for tecnica in tecnicas:
                dados_linha = {**identificacao, "vetorizador": nome_vetorizador, "classificador": nome_classificador,
                               "tecnica_balanceamento": tecnica}
                if matrizes is None:
                    salvar_linhas(arquivo, [{**dados_linha, "status": "erro", "detalhe": erro_vetorizacao[:300]}])
                    continue
                try:
                    matriz_treino, rotulos_treino = aplicar_balanceamento(matrizes["treino"], conceitos[divisao["treino"]], tecnica)
                    modelo, parametros_treino = criar_classificador(nome_classificador, rotulos_treino, tecnica)
                    usar_matriz_densa = nome_classificador == "LDA"
                    resultados, tempo, codificador = treinar_e_avaliar(
                        modelo, parametros_treino, matriz_treino, rotulos_treino, matrizes, conceitos_por_conjunto,
                        conceitos_da_disciplina, usar_matriz_densa=usar_matriz_densa)
                    resultados["teste"].update(explicar_modelo(
                        modelo, matrizes["teste"], conceitos_por_conjunto["teste"], permutacoes, nomes_palavras,
                        codificador, usar_matriz_densa, conceitos_da_disciplina))
                    salvar_linhas(arquivo, linhas_de_resultado(dados_linha, resultados, tempo, len(rotulos_treino)))
                except TecnicaNaoAplicavel as motivo:
                    salvar_linhas(arquivo, [{**dados_linha, "status": "nao_aplicavel", "detalhe": str(motivo)}])
                except Exception as erro:
                    salvar_linhas(arquivo, [{**dados_linha, "status": "erro", "detalhe": f"{type(erro).__name__}: {erro}"[:300]}])


def executar_treinos(contexto, tecnicas, arquivo, numero_experimento, disciplinas=None):
    iniciar_arquivo(arquivo)
    instancias = contexto["instancias"]
    if disciplinas is None:
        disciplinas = sorted(instancias["COD_DISC"].unique())
    inicio = time.perf_counter()
    for posicao, disciplina in enumerate(disciplinas, start=1):
        grupo = instancias[instancias["COD_DISC"] == disciplina]
        executar_disciplina(contexto, disciplina, grupo, tecnicas, arquivo, numero_experimento)
        decorrido = (time.perf_counter() - inicio) / 60
        previsao = decorrido / posicao * (len(disciplinas) - posicao)
        print(f"[{posicao}/{len(disciplinas)}] {disciplina}: {len(grupo)} instâncias | "
              f"{decorrido:.1f} min decorridos | cerca de {previsao:.1f} min restantes", flush=True)
    print(f"Resultados salvos em: {arquivo}")
    imprimir_resumo(arquivo)


def ler_resultados(arquivo):
    return pd.read_csv(arquivo, sep=";", decimal=",", encoding="utf-8-sig", dtype={"disciplina": str})


def imprimir_resumo(arquivo):
    resultados = ler_resultados(arquivo)
    ok = resultados[(resultados["status"] == "ok") & (resultados["conjunto"] == "validacao")]
    print("\nStatus dos treinos:", resultados.drop_duplicates(
        ["disciplina", "vetorizador", "classificador", "tecnica_balanceamento"])["status"].value_counts().to_dict())
    if ok.empty:
        return
    resumo = (ok.groupby(["vetorizador", "classificador", "tecnica_balanceamento"], dropna=False)["f1_macro"].mean()
              .sort_values(ascending=False).head(10).round(4))
    print("Melhores combinações (F1 macro médio na validação):")
    print(resumo.to_string())
    print()


# ---------------------------------------------------------------------------
# Experimentos
# ---------------------------------------------------------------------------
def executar_experimento_1(dados, pasta, disciplinas=None):
    contexto = preparar_experimento(dados, 1)
    executar_treinos(contexto, ["nenhuma"], caminho_resultado(pasta, 1), 1, disciplinas)


def executar_experimento_2(dados, pasta, disciplinas=None):
    contexto = preparar_experimento(dados, 2)
    executar_treinos(contexto, ["nenhuma"], caminho_resultado(pasta, 2), 2, disciplinas)


def executar_experimento_3(dados, pasta, experimento_base, disciplinas=None):
    contexto = preparar_experimento(dados, experimento_base)
    executar_treinos(contexto, TECNICAS_BALANCEAMENTO, caminho_resultado(pasta, 3), 3, disciplinas)


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------
def exibir_menu():
    print("\n===== EXPERIMENTOS =====")
    print("1 - Experimento 1: texto bruto do conteúdo perdido")
    print("2 - Experimento 2: perda por tópico da ementa (GSI001 a GSI020)")
    print("3 - Experimento 3: balanceamento sobre o Experimento 1 ou 2")
    print("4 - Executar os três experimentos em sequência")
    print("0 - Sair")


def escolher_experimento_base():
    """Pergunta sobre qual experimento o balanceamento será aplicado; None cancela."""
    while True:
        print("\nAplicar o balanceamento sobre qual experimento?")
        print("1 - Experimento 1: texto bruto do conteúdo perdido")
        print("2 - Experimento 2: perda por tópico da ementa (GSI001 a GSI020)")
        print("0 - Cancelar")
        opcao = input("Escolha uma opção: ").strip()
        if opcao == "0":
            return None
        if opcao in ("1", "2"):
            return int(opcao)
        print("Opção inválida.")


def executar_opcao(opcao, dados):
    experimento_base = None
    if opcao in ("3", "4"):
        experimento_base = escolher_experimento_base()
        if experimento_base is None:
            print("Operação cancelada.")
            return
    pasta = criar_pasta_execucao()
    print(f"Pasta de resultados: {pasta}")
    if opcao == "1":
        executar_experimento_1(dados, pasta)
    elif opcao == "2":
        executar_experimento_2(dados, pasta)
    elif opcao == "3":
        executar_experimento_3(dados, pasta, experimento_base)
    else:
        executar_experimento_1(dados, pasta)
        executar_experimento_2(dados, pasta)
        executar_experimento_3(dados, pasta, experimento_base)


def principal():
    dados = None
    while True:
        exibir_menu()
        opcao = input("Escolha uma opção: ").strip()
        if opcao == "0":
            print("Encerrando.")
            return
        if opcao not in ("1", "2", "3", "4"):
            print("Opção inválida.")
            continue
        try:
            if dados is None:
                dados = carregar_dados()
            executar_opcao(opcao, dados)
        except KeyboardInterrupt:
            print("\nExecução interrompida. Os resultados já gravados foram mantidos.")
        except Exception:
            print("\nErro durante a execução:")
            traceback.print_exc()


if __name__ == "__main__":
    principal()
