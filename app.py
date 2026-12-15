import json
import os
import time
import re
import unicodedata
import pandas as pd
from PIL import Image
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Auditoria de Canhotas v1.1", layout="wide")
st.title("🛡️ Painel de Auditoria Operacional e Grafotécnica")

api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("Chave GEMINI_API_KEY não encontrada nos Secrets do Streamlit.")
    st.stop()

client = genai.Client(api_key=api_key)

PASTA_GABARITOS = "gabaritos"
EXTENSOES_IMAGEM = (".jpg", ".jpeg", ".png", ".webp")

def normalizar_texto_base(texto):
    if not texto:
        return ""
    texto_norm = unicodedata.normalize("NFD", str(texto)).encode("ascii", "ignore").decode("utf-8")
    texto_limpo = re.sub(r"[^A-Z0-9 ]", " ", texto_norm.upper().strip())
    return re.sub(r"\s+", " ", texto_limpo).strip()

def normalizar_nome_arquivo(texto):
    base = normalizar_texto_base(texto)
    return base.replace(" ", "_") if base else "DESCONHECIDO"

def carregar_gabaritos(pasta=PASTA_GABARITOS):
    """
    Lê dinamicamente os arquivos de assinatura da pasta /gabaritos.
    Retorna um dicionário: { "NOME OFICIAL": "caminho/do/arquivo.ext" }
    """
    mapa = {}
    if not os.path.isdir(pasta):
        return mapa

    for arquivo in sorted(os.listdir(pasta)):
        caminho = os.path.join(pasta, arquivo)
        if not os.path.isfile(caminho):
            continue
        nome_sem_ext, ext = os.path.splitext(arquivo)
        if ext.lower() not in EXTENSOES_IMAGEM:
            continue

        nome_oficial = normalizar_texto_base(nome_sem_ext.replace("_", " "))
        if nome_oficial and nome_oficial not in mapa:
            mapa[nome_oficial] = caminho

    return mapa

def identificar_colaborador(nome_lido, mapa_gabaritos):
    nome_norm = normalizar_texto_base(nome_lido)
    if not nome_norm or nome_norm in {"N A", "NA", "DESCONHECIDO", "NONE"}:
        return None

    # 1. Correspondência exata
    if nome_norm in mapa_gabaritos:
        return nome_norm

    # 2. Correspondência por inclusão (ex.: nome completo vs. leitura parcial)
    for colab in mapa_gabaritos.keys():
        if colab in nome_norm or nome_norm in colab:
            return colab

    # 3. Correspondência por tokens (ex.: primeiro e último nome)
    tokens_lidos = set(nome_norm.split())
    if len(tokens_lidos) >= 2:
        for colab in mapa_gabaritos.keys():
            tokens_colab = set(colab.split())
            if len(tokens_lidos.intersection(tokens_colab)) >= 2:
                return colab

    return None

def limpar_e_parsear_json(texto_resposta):
    if not texto_resposta:
        raise ValueError("A resposta da API retornou vazia.")
    texto_limpo = re.sub(r"^```json\s*", "", texto_resposta.strip(), flags=re.MULTILINE)
    texto_limpo = re.sub(r"^```\s*", "", texto_limpo, flags=re.MULTILINE)
    texto_limpo = re.sub(r"```$", "", texto_limpo, flags=re.MULTILINE).strip()
    return json.loads(texto_limpo)

def obter_modelos_candidatos(client):
    modelos_prioritarios = [
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
        "gemini-1.5-pro"
    ]
    modelos_detectados = []
    try:
        for m in client.models.list():
            nome = getattr(m, "name", "") or getattr(m, "model_id", "")
            nome_limpo = nome.replace("models/", "")
            methods = getattr(m, "supported_generation_methods", []) or getattr(m, "supported_actions", [])
            if not methods or "generateContent" in str(methods):
                if nome_limpo and "gemini" in nome_limpo and nome_limpo not in modelos_detectados:
                    modelos_detectados.append(nome_limpo)
    except Exception:
        pass

    lista_final = modelos_detectados + [m for m in modelos_prioritarios if m not in modelos_detectados]
    return lista_final if lista_final else modelos_prioritarios

def processar_com_fallback(client, prompt, contents):
    modelos_candidatos = obter_modelos_candidatos(client)
    erros = []

    for modelo in modelos_candidatos:
        for tentativa in range(2):
            try:
                response = client.models.generate_content(
                    model=modelo,
                    contents=[prompt] + contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0  # TRAVAMENTO DETERMINÍSTICO (Zero variabilidade)
                    ),
                )
                return limpar_e_parsear_json(response.text)
            except Exception as err:
                msg = str(err)
                erros.append(f"[{modelo}] {msg}")
                if any(code in msg for code in ["503", "429", "RESOURCE_EXHAUSTED"]):
                    time.sleep(2 * (tentativa + 1))
                    continue
                if "404" in msg or "NOT_FOUND" in msg:
                    break
                break
    raise RuntimeError("Falha na comunicação com a API Gemini:\n" + "\n".join(erros))

mapa_gabaritos = carregar_gabaritos(PASTA_GABARITOS)
colaboradores_ativos = sorted(mapa_gabaritos.keys())

with st.sidebar:
    st.subheader("📁 Base de Gabaritos Ativa")
    st.caption(f"Pasta monitorada: `{PASTA_GABARITOS}/`")
    st.metric("Colaboradores Detectados", len(colaboradores_ativos))
    if colaboradores_ativos:
        with st.expander("Ver colaboradores carregados"):
            for c in colaboradores_ativos:
                st.write(f"• {c} (`{os.path.basename(mapa_gabaritos[c])}`)")
    else:
        st.warning("Nenhum gabarito encontrado na pasta.")

# Interface de Entrada
col1, col2 = st.columns(2)
with col1:
    canhotas_files = st.file_uploader("1. Lote de Canhotas (PDF ou Imagem)", type=["pdf", "png", "jpg", "jpeg"], accept_multiple_files=True)
with col2:
    fatura_file = st.file_uploader("2. Fatura / Relatório Mensal", type=["pdf", "png", "jpg", "jpeg"])

if st.button("🚀 Executar Auditoria", type="primary"):
    if not canhotas_files or not fatura_file:
        st.warning("Envie as canhotas e a fatura para iniciar.")
    elif not mapa_gabaritos:
        st.error(f"Nenhuma assinatura de referência encontrada em `{PASTA_GABARITOS}/`.")
    else:
        try:
            # Etapa 1: Leitura da Fatura
            with st.spinner("Analisando Fatura e extraindo totais declarados..."):
                fatura_file.seek(0)
                if fatura_file.type == "application/pdf":
                    fatura_contents = [types.Part.from_bytes(data=fatura_file.read(), mime_type="application/pdf")]
                else:
                    fatura_contents = [Image.open(fatura_file)]

                prompt_fatura = """
                Analise o relatório/fatura mensal e extraia o TOTAL GERAL DE PEÇAS/SERVIÇOS FATURADOS (somatório de todas as quantidades de itens do documento).

                Responda exclusivamente no formato JSON estrito:
                {
                    "quantidade_total_faturada": 0,
                    "valor_total_fatura": 0.0
                }
                """
                dados_fatura = processar_com_fallback(client, prompt_fatura, fatura_contents)
                total_exigido_fatura = int(dados_fatura.get("quantidade_total_faturada", 0))

            # Etapa 2: Leitura e Perícia das Canhotas
            with st.spinner(f"Auditando lote de {len(canhotas_files)} canhotas..."):
                canhotas_processadas = []
                lista_referencia_prompt = "\n".join(f"- {nome}" for nome in colaboradores_ativos)

                for c_file in canhotas_files:
                    c_file.seek(0)
                    if c_file.type == "application/pdf":
                        c_contents = [types.Part.from_bytes(data=c_file.read(), mime_type="application/pdf")]
                        imagem_preview = None
                    else:
                        img = Image.open(c_file)
                        c_contents = [img]
                        imagem_preview = img

                    prompt_leitura = f"""
                    Analise esta canhota e extraia:
                    1. O nome do colaborador no campo 'Colaborador' ou assinatura/identificação. Priorize associar ao nome mais compatível da relação oficial abaixo quando houver correspondência clara; se não houver identificação legível, retorne "N/A".
                    2. A quantidade inteira de peças/itens do documento.

                    RELAÇÃO OFICIAL DE COLABORADORES (BASE DE GABARITOS):
                    {lista_referencia_prompt}

                    Responda exclusivamente no formato JSON estrito:
                    {{
                        "colaborador": "NOME DO COLABORADOR OU N/A",
                        "quantidade": 1
                    }}
                    """
                    res_leitura = processar_com_fallback(client, prompt_leitura, c_contents)

                    nome_lido = res_leitura.get("colaborador", "N/A")
                    qtd_item = int(res_leitura.get("quantidade", 1))
                    colaborador_oficial = identificar_colaborador(nome_lido, mapa_gabaritos)

                    status_grafotecnico = "SEM_GABARITO"
                    detalhe_grafotecnico = "Colaborador não identificado ou sem imagem de referência na pasta /gabaritos."
                    gabarito_path = None

                    if colaborador_oficial and colaborador_oficial in mapa_gabaritos:
                        gabarito_path = mapa_gabaritos[colaborador_oficial]
                        if os.path.exists(gabarito_path):
                            gabarito_img = Image.open(gabarito_path)

                            prompt_grafotecnico = """
                            Você é um perito grafotécnico automatizado. Compare a ASSINATURA do documento de canhota com a ASSINATURA DO GABARITO DE REFERÊNCIA.

                            DIRETRIZES DE AUDITORIA:
                            - Analise a estrutura morfológica dos traços, a inclinação geral e as letras maiúsculas/iniciais.
                            - Ignore pequenas divergências provocadas por iluminação, compressão da foto, ângulo da câmera ou textura do papel.
                            - Classifique como 'CONFORME' se a caligrafia indicar o mesmo punho escritor do gabarito.
                            - Classifique como 'SUSPEITA_DIVERGENCIA' apenas se for visivelmente uma assinatura de outra pessoa ou fraude evidente.

                            Responda em JSON estrito:
                            {
                                "resultado_assinatura": "CONFORME" ou "SUSPEITA_DIVERGENCIA" ou "AUSENTE",
                                "justificativa": "resumo objetivo dos traços e convergências observadas"
                            }
                            """
                            res_grafo = processar_com_fallback(client, prompt_grafotecnico, c_contents + [gabarito_img])
                            status_grafotecnico = res_grafo.get("resultado_assinatura", "SUSPEITA_DIVERGENCIA")
                            detalhe_grafotecnico = res_grafo.get("justificativa", "")

                    canhotas_processadas.append({
                        "nome_arquivo": c_file.name,
                        "colaborador_lido": nome_lido,
                        "colaborador_oficial": colaborador_oficial if colaborador_oficial else "NÃO CADASTRADO",
                        "quantidade": qtd_item,
                        "status_grafotecnico": status_grafotecnico,
                        "detalhe_grafotecnico": detalhe_grafotecnico,
                        "imagem_original": imagem_preview,
                        "gabarito_path": gabarito_path
                    })

            # Cálculo de Métricas Consolidadas
            total_auditado = sum(item["quantidade"] for item in canhotas_processadas if item["status_grafotecnico"] == "CONFORME")
            diferenca = total_auditado - total_exigido_fatura

            st.divider()
            st.subheader("📊 Painel de Conciliação Financeira e Operacional")

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Exigido (Fatura)", f"{total_exigido_fatura} un")
            m2.metric("Total Validadas (Canhotas)", f"{total_auditado} un", delta=f"{diferenca} un vs Fatura")

            if diferenca == 0:
                m3.success("✅ AUDITORIA CONFORMADA (100% BATEU)")
            elif diferenca > 0:
                m3.warning(f"⚠️ ATENÇÃO: Excesso de {diferenca} itens nas canhotas.")
            else:
                m3.error(f"❌ DIVERGÊNCIA: Faltam {abs(diferenca)} itens comprovados.")

            st.divider()
            st.subheader("👥 Relação de Colaboradores Validados")

            df_canhotas = pd.DataFrame(canhotas_processadas)

            for colab, group in df_canhotas.groupby("colaborador_oficial"):
                qtd_total_colab = group["quantidade"].sum()
                status_geral = "CONFORME" if all(s == "CONFORME" for s in group["status_grafotecnico"]) else "SUSPEITO"

                c_nome, c_qtd, c_status, c_acao = st.columns([3, 2, 2, 2])

                c_nome.write(f"**{colab}**")
                c_qtd.write(f"**{qtd_total_colab}** item(ns)")

                if status_geral == "CONFORME":
                    c_status.markdown("🟢 **Validações OK**")
                else:
                    c_status.markdown("🔴 **Requer Atenção**")

                with c_acao:
                    with st.popover("🔍 Ver Evidências"):
                        st.markdown(f"### Detalhes de Auditoria - {colab}")
                        for idx, row in group.iterrows():
                            st.write(f"**Canhota:** `{row['nome_arquivo']}` | **Qtd:** {row['quantidade']}")
                            st.caption(f"**Parecer:** {row['status_grafotecnico']} - {row['detalhe_grafotecnico']}")

                            sub_col1, sub_col2 = st.columns(2)
                            with sub_col1:
                                if row["imagem_original"]:
                                    st.image(row["imagem_original"], caption="Canhota Processada", use_container_width=True)
                                else:
                                    st.info("Documento em formato PDF.")
                            with sub_col2:
                                if row["gabarito_path"]:
                                    st.image(row["gabarito_path"], caption="Gabarito de Assinatura", use_container_width=True)
                                else:
                                    st.warning("Gabarito não cadastrado.")
                            st.divider()

        except Exception as e:
            st.error("Erro durante a execução da auditoria:")
            st.code(str(e))
