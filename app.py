import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List

import streamlit as st
from groq import Groq
from pydantic import BaseModel, Field

from dotenv import load_dotenv

from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)


load_dotenv()

DB_PATH = "turismo_viagens.db"
MODEL_NAME = "openai/gpt-oss-120b"


# ==============================================================================
# 1. ESQUEMA DE DADOS (PYDANTIC)
# ==============================================================================
class PassagemInfo(BaseModel):
    companhias_sugeridas: List[str] = Field(description="Companhias aéreas ou terrestres que operam a rota")
    faixa_preco_estimada: str = Field(description="Estimativa de valores ida e volta em BRL")
    melhor_epoca_compra: str = Field(description="Antecedência e período mais econômico")
    dicas_economia: str = Field(description="Estratégias práticas para reduzir custos de deslocamento")


class TransporteLocalInfo(BaseModel):
    preco_onibus_local: str = Field(description="Valor médio da passagem de ônibus urbano local")
    preco_metro_trem: str = Field(description="Valor médio da passagem de metrô, VLT ou trem urbano")
    integracao_e_passes: str = Field(description="Regras de integração, cartão de transporte ou passes diários/turísticos")
    dicas_deslocamento: str = Field(description="Orientações práticas para usar transporte público no destino")


class PontoTuristico(BaseModel):
    nome: str
    categoria: str
    descricao: str
    custo_medio_entrada: str


class Restaurante(BaseModel):
    nome: str
    especialidade: str
    faixa_preco: str
    destaque: str


class DiaRoteiro(BaseModel):
    dia: int
    titulo: str
    manha: str
    tarde: str
    noite: str


class PlanejamentoViagem(BaseModel):
    resumo_destino: str
    passagens: PassagemInfo
    transporte_local: TransporteLocalInfo
    pontos_turisticos: List[PontoTuristico]
    melhores_restaurantes: List[Restaurante]
    melhores_lugares_visitar: List[str]
    roteiro_diario: List[DiaRoteiro]


# ==============================================================================
# 2. BANCO DE DADOS (SQLITE3)
# ==============================================================================
def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS roteiros (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            origem TEXT NOT NULL,
            destino TEXT NOT NULL,
            dias INTEGER NOT NULL,
            orcamento_estilo TEXT NOT NULL,
            dados_json TEXT NOT NULL,
            criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def salvar_roteiro(
    origem: str,
    destino: str,
    dias: int,
    orcamento_estilo: str,
    dados: Dict[str, Any],
) -> int:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO roteiros (origem, destino, dias, orcamento_estilo, dados_json, criado_em)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            origem.strip(),
            destino.strip(),
            dias,
            orcamento_estilo,
            json.dumps(dados, ensure_ascii=False),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    novo_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return novo_id


def listar_roteiros() -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM roteiros ORDER BY criado_em DESC")
    linhas = cursor.fetchall()
    conn.close()

    resultados = []
    for linha in linhas:
        item = dict(linha)
        item["dados"] = json.loads(item["dados_json"])
        resultados.append(item)
    return resultados


def excluir_roteiro(roteiro_id: int) -> None:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM roteiros WHERE id = ?", (roteiro_id,))
    conn.commit()
    conn.close()


# ==============================================================================
# 3. AGENTE INTELIGENTE (GROQ API)
# ==============================================================================
def resolver_chave_api(modo_uso: str, chave_informada: str) -> str:
    if modo_uso == "Acesso livre para todos":
        chave = os.getenv("GROQ_API_KEY", "").strip()
        if not chave:
            raise ValueError(
                "Acesso livre ativo, mas GROQ_API_KEY não está configurada no ambiente ou na Render."
            )
        return chave

    chave = (chave_informada or os.getenv("GROQ_API_KEY", "")).strip()
    if not chave:
        raise ValueError("Informe uma chave da API Groq ou escolha 'Acesso livre para todos'.")
    return chave


def gerar_planejamento_viagem(
    api_key: str,
    origem: str,
    destino: str,
    dias: int,
    perfil_viagem: str,
) -> Dict[str, Any]:
    client = Groq(api_key=api_key)
    schema_exemplo = json.dumps(PlanejamentoViagem.model_json_schema(), ensure_ascii=False)

    prompt_sistema = (
        "Você é um Agente Especialista em Turismo, Logística Aérea, Mobilidade Urbana e Planejamento de Roteiros. "
        "Forneça levantamentos precisos, formais e bem estruturados sobre valores estimados de passagens, "
        "tarifas de transporte local (ônibus, metrô, trem e passes), principais pontos turísticos, "
        "gastronomia de destaque e roteiros diários otimizados. "
        "Responda EXCLUSIVAMENTE em formato JSON válido seguindo estritamente o esquema solicitado, em português do Brasil."
    )

    prompt_usuario = f"""
    Elabore um planejamento completo de viagem com os seguintes parâmetros:
    - Cidade de Origem: {origem}
    - Destino Escolhido: {destino}
    - Duração da Estadia: {dias} dias
    - Perfil/Orçamento: {perfil_viagem}

    Inclua:
    1. Estimativa de valores de passagens (aéreas/terrestres) entre {origem} e {destino}, companhias operantes e dicas de compra.
    2. Custos de transporte local em {destino}: preço médio de ônibus urbano local, metrô/VLT/trem urbano, regras de integração/cartões/passes diários e dicas de deslocamento.
    3. Lista dos principais pontos turísticos com categoria, descrição objetiva e estimativa de ingresso.
    4. Seleção dos melhores restaurantes locais com especialidade e faixa de preço.
    5. Lista complementar dos melhores lugares, bairros ou regiões para visitar.
    6. Roteiro detalhado dia a dia (manhã, tarde e noite) para os {dias} dias.

    Retorne estritamente neste JSON Schema:
    {schema_exemplo}
    """

    resposta = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": prompt_usuario},
        ],
        temperature=0.3,
        response_format={"type": "json_object"},
    )

    conteudo = resposta.choices[0].message.content
    dados_validados = PlanejamentoViagem.model_validate_json(conteudo)
    return dados_validados.model_dump()


# ==============================================================================
# 4. INTERFACE GRÁFICA (STREAMLIT)
# ==============================================================================
st.set_page_config(
    page_title="Agente Inteligente de Turismo e Roteiros",
    page_icon="✈️",
    layout="wide",
)

init_db()


def renderizar_resultado(dados: Dict[str, Any], origem: str, destino: str, dias: int) -> None:
    st.subheader(f"Planejamento Executivo: {origem} → {destino} ({dias} dias)")
    st.info(dados.get("resumo_destino", ""))

    st.markdown("### 1. Estimativa de Passagens e Deslocamento")
    passagens = dados.get("passagens", {})
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Faixa de Preço Estimada (Ida e Volta)", passagens.get("faixa_preco_estimada", "N/D"))
        st.write("**Companhias Operantes:**", ", ".join(passagens.get("companhias_sugeridas", [])))
    with col2:
        st.write("**Melhor Época para Compra:**", passagens.get("melhor_epoca_compra", ""))
        st.write("**Estratégia de Economia:**", passagens.get("dicas_economia", ""))

    st.markdown("### 1B. Transporte Local (Ônibus, Metrô e Passes)")
    transporte = dados.get("transporte_local", {})
    t_col1, t_col2, t_col3 = st.columns(3)
    with t_col1:
        st.metric("Ônibus Local", transporte.get("preco_onibus_local", "N/D"))
    with t_col2:
        st.metric("Metrô / Trem", transporte.get("preco_metro_trem", "N/D"))
    with t_col3:
        st.write("**Integração / Passes:**", transporte.get("integracao_e_passes", ""))
    if transporte.get("dicas_deslocamento"):
        st.write("**Dicas de Mobilidade:**", transporte.get("dicas_deslocamento", ""))

    st.divider()

    col_tur, col_lug = st.columns([2, 1])
    with col_tur:
        st.markdown("### 2. Principais Pontos Turísticos")
        for pt in dados.get("pontos_turisticos", []):
            with st.expander(f"{pt['nome']} — {pt['categoria']} ({pt['custo_medio_entrada']})"):
                st.write(pt["descricao"])

    with col_lug:
        st.markdown("### 3. Melhores Lugares para Visitar")
        for lugar in dados.get("melhores_lugares_visitar", []):
            st.markdown(f"- {lugar}")

    st.divider()

    st.markdown("### 4. Melhores Restaurantes Recomendados")
    restaurantes = dados.get("melhores_restaurantes", [])
    if restaurantes:
        st.table(
            [
                {
                    "Restaurante": r["nome"],
                    "Especialidade": r["especialidade"],
                    "Faixa de Preço": r["faixa_preco"],
                    "Diferencial": r["destaque"],
                }
                for r in restaurantes
            ]
        )

    st.divider()

    st.markdown("### 5. Roteiro Cronológico Detalhado")
    for dia_item in dados.get("roteiro_diario", []):
        with st.container(border=True):
            st.markdown(f"#### Dia {dia_item['dia']}: {dia_item['titulo']}")
            c_m, c_t, c_n = st.columns(3)
            with c_m:
                st.markdown("**Manhã**")
                st.write(dia_item["manha"])
            with c_t:
                st.markdown("**Tarde**")
                st.write(dia_item["tarde"])
            with c_n:
                st.markdown("**Noite**")
                st.write(dia_item["noite"])


with st.sidebar:
    st.header("Modo de Uso")
    modo_uso = st.radio(
        "Escolha o modo de acesso:",
        ["Acesso livre para todos", "Informar chave Groq"],
    )

    chave_informada = ""
    if modo_uso == "Acesso livre para todos":
        st.success("Aberto para qualquer pessoa usar sem digitar chave.")
    else:
        chave_informada = st.text_input(
            "Chave da API Groq (GROQ_API_KEY)",
            value=os.getenv("GROQ_API_KEY", ""),
            type="password",
            placeholder="gsk_...",
        )

    st.caption(f"Modelo: {MODEL_NAME}")

    st.divider()
    st.header("Histórico Salvo (SQLite3)")
    historico = listar_roteiros()
    if not historico:
        st.write("Nenhum roteiro armazenado.")
    else:
        for item in historico:
            label = f"{item['origem']} → {item['destino']} ({item['dias']}d)"
            c1, c2 = st.columns([4, 1])
            with c1:
                if st.button(label, key=f"load_{item['id']}", use_container_width=True):
                    st.session_state["roteiro_ativo"] = item
            with c2:
                if st.button("🗑️", key=f"del_{item['id']}", help="Excluir roteiro"):
                    excluir_roteiro(item["id"])
                    if st.session_state.get("roteiro_ativo", {}).get("id") == item["id"]:
                        del st.session_state["roteiro_ativo"]
                    st.rerun()

st.title("Agente de Planejamento de Viagens e Turismo")
st.write(
    "Pesquisa de valores estimados de passagens, ônibus locais, metrô, pontos turísticos, "
    "restaurantes, melhores lugares para visitar e roteiro diário com persistência em SQLite3."
)

with st.form("form_pesquisa_viagem"):
    col_a, col_b, col_c, col_d = st.columns([2, 2, 1, 2])
    with col_a:
        origem = st.text_input("Cidade de Origem", placeholder="Ex.: São Paulo, SP")
    with col_b:
        destino = st.text_input("Destino Desejado", placeholder="Ex.: Lisboa, Portugal")
    with col_c:
        dias = st.number_input("Dias", min_value=1, max_value=30, value=5)
    with col_d:
        perfil = st.selectbox(
            "Perfil de Orçamento",
            ["Econômico", "Intermediário / Conforto", "Executivo / Luxo", "Familiar", "Cultural e Gastronômico"],
        )

    submetido = st.form_submit_button("Gerar Pesquisa e Roteiro Completo", type="primary")

if submetido:
    if not origem or not destino:
        st.warning("Preencha a Cidade de Origem e o Destino Desejado.")
    else:
        with st.spinner("Gerando planejamento e salvando no SQLite3..."):
            try:
                api_key = resolver_chave_api(modo_uso, chave_informada)
                resultado = gerar_planejamento_viagem(
                    api_key=api_key,
                    origem=origem,
                    destino=destino,
                    dias=int(dias),
                    perfil_viagem=perfil,
                )
                novo_id = salvar_roteiro(origem, destino, int(dias), perfil, resultado)
                st.session_state["roteiro_ativo"] = {
                    "id": novo_id,
                    "origem": origem,
                    "destino": destino,
                    "dias": int(dias),
                    "orcamento_estilo": perfil,
                    "dados": resultado,
                }
                st.success("Planejamento salvo no banco de dados SQLite3.")
            except Exception as erro:
                st.error(f"Erro ao gerar planejamento: {erro}")

if "roteiro_ativo" in st.session_state:
    ativo = st.session_state["roteiro_ativo"]
    renderizar_resultado(
        dados=ativo["dados"],
        origem=ativo["origem"],
        destino=ativo["destino"],
        dias=ativo["dias"],
    )