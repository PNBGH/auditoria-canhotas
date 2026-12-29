import json
import os
import time
import re
import unicodedata
from datetime import datetime, timezone
import pandas as pd
from PIL import Image
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Auditoria de Canhotas v2.1", layout="wide")
st.title("🛡️ Painel de Auditoria Operacional e Grafotécnica")

api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("Chave GEMINI_API_KEY não encontrada nos Secrets do Streamlit.")
    st.stop()

client = genai.Client(api_key=api_key)

PASTA_GABARITOS = "gabaritos"
EXTENSOES_IMAGEM = (".jpg", ".jpeg", ".png", ".webp")

# Faixas calibradas de confiança grafotécnica (0% a 100%)
LIMIAR_VALIDADO = 80   # >= 80%: Validado (verde)
LIMIAR_ATENCAO = 40    # 40% a 79%: Requer Atenção (amarelo) | < 40%: Invalidado (vermelho)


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


def identificar_colaborador(candidatos_texto, mapa_gabaritos):
    """
    Cruza candidatos extraídos (campo Colaborador + assinatura Cliente)
    com os nomes oficiais carregados da pasta /gabaritos.
    """
    if isinstance(candidatos_texto, str):
        candidatos_texto = [candidatos_texto]

    textos_validos = []
    for t in candidatos_texto or []:
        norm = normalizar_texto_base(t)
        if norm and norm not in {"N A", "NA", "DESCONHECIDO", "NONE", "ILEGIVEL"}:
            textos_validos.append(norm)

    if not textos_validos:
        return None

    # 1. Correspondência exata
    for norm in textos_validos:
        if norm in mapa_gabaritos:
            return norm

    # 2. Correspondência por inclusão unívoca
    for norm in textos_validos:
        matches = [colab for colab in mapa_gabaritos.keys() if norm in colab or colab in norm]
        if len(matches) == 1:
            return matches[0]

    # 3. Correspondência por interseção de tokens (>= 2 palavras)
    for norm in textos_validos:
        tokens_lidos = set(norm.split())
        if len(tokens_lidos) >= 2:
            melhor_colab = None
            maior_inter = 0
            for colab in mapa_gabaritos.keys():
                inter = len(tokens_lidos.intersection(set(colab.split())))
                if inter >= 2 and inter > maior_inter:
                    maior_inter = inter
                    melhor_colab = colab
            if melhor_colab:
                return melhor_colab

    # 4. Fallback por primeiro nome único na base
    for norm in textos_validos:
        primeiro_token = norm.split()[0]
        if len(primeiro_token) >= 4:
            matches = [colab for colab in mapa_gabaritos.keys() if colab.split()[0] == primeiro_token]
            if len(matches) == 1:
                return matches[0]

    return None


def classificar_por_score(score):
    if score >= LIMIAR_VALIDADO:
        return "VALIDADO"
    if score >= LIMIAR_ATENCAO:
        return "REQUER_ATENCAO"
    return "INVALIDADO"


def limpar_e_parsear_json(texto_resposta):
    if not texto_resposta:
        raise ValueError("A resposta da API retornou vazia.")
    texto_limpo = re.sub(r"^```json\s*", "", texto_resposta.strip(), flags=re.MULTILINE)
    texto_limpo = re.sub(r"^```\s*", "", texto_limpo, flags=re.MULTILINE)
    texto_limpo = re.sub(r"```$", "", texto_limpo, flags=re.MULTILINE).strip()
    return json.loads(texto_limpo)


@st.cache_data(ttl=3600, show_spinner=False)
def obter_modelos_candidatos_cacheados(_client):
    modelos_prioritarios = [
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
        "gemini-1.5-pro"
    ]
    modelos_detectados = []
    try:
        for m in _client.models.list():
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
    modelos_candidatos = obter_modelos_candidatos_cacheados(client)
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


def registrar_override(idx, status_final=None, quantidade_final=None, decisao_manual=None):
    item = st.session_state["resultados_auditoria"][idx]
    if status_final is not None:
        item["status_final"] = status_final
    if decisao_manual is not None:
        item["decisao_manual"] = decisao_manual
    if quantidade_final is not None:
        qtd_int = max(0, int(quantidade_final))
        item["quantidade_final"] = qtd_int
        item["quantidade"] = qtd_int
        item["alterado_manual_qtd"] = (qtd_int != item["quantidade_ia"])
    item["timestamp_override"] = datetime.now(timezone.utc).isoformat()


def montar_payload_exportacao(canhotas, total_fatura, valor_fatura, nome_fatura):
    registros = []
    for item in canhotas:
        qtd_ia = int(item.get("quantidade_ia", item.get("quantidade", 0)))
        qtd_final = int(item.get("quantidade_final", item.get("quantidade", 0)))
        registros.append({
            "id": item["id"],
            "nome_arquivo": item["nome_arquivo"],
            "colaborador_lido": item["colaborador_lido"],
            "colaborador_oficial": item["colaborador_oficial"],
            "itens_resumo": item["itens_resumo"],
            "quantidade_ia": qtd_ia,
            "quantidade_final": qtd_final,
            "alterado_manual_qtd": bool(item.get("alterado_manual_qtd", qtd_final != qtd_ia)),
            "score_ia": int(item["score_ia"]),
            "status_ia": item["status_ia"],
            "status_final": item["status_final"],
            "decisao_manual": item.get("decisao_manual"),
            "timestamp_override": item.get("timestamp_override"),
            "detalhe_grafotecnico": item["detalhe_grafotecnico"],
        })

    total_validado = sum(r["quantidade_final"] for r in registros if r["status_final"] == "VALIDADO")
    total_invalidado = sum(r["quantidade_final"] for r in registros if r["status_final"] == "INVALIDADO")
    total_pendente = sum(r["quantidade_final"] for r in registros if r["status_final"] == "REQUER_ATENCAO")

    return {
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
        "fatura_arquivo": nome_fatura,
        "total_exigido_fatura": int(total_fatura),
        "valor_total_fatura": float(valor_fatura),
        "total_validado_canhotas": int(total_validado),
        "total_invalidado_canhotas": int(total_invalidado),
        "total_pendente_canhotas": int(total_pendente),
        "diferenca_vs_fatura": int(total_validado - total_fatura),
        "itens": registros,
    }


# Estado persistente para override manual em tempo real
if "resultados_auditoria" not in st.session_state:
    st.session_state["resultados_auditoria"] = None
if "total_exigido_fatura" not in st.session_state:
    st.session_state["total_exigido_fatura"] = 0
if "valor_total_fatura" not in st.session_state:
    st.session_state["valor_total_fatura"] = 0.0
if "nome_fatura_atual" not in st.session_state:
    st.session_state["nome_fatura_atual"] = ""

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

    st.divider()
    st.subheader("⚖️ Régua de Confiança")
    st.markdown(
        f"- 🟢 **Validado:** `≥ {LIMIAR_VALIDADO}%`\n"
        f"- 🟡 **Requer Atenção:** `{LIMIAR_ATENCAO}% a {LIMIAR_VALIDADO - 1}%`\n"
        f"- 🔴 **Invalidado:** `< {LIMIAR_ATENCAO}%`"
    )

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
                st.session_state["total_exigido_fatura"] = int(dados_fatura.get("quantidade_total_faturada", 0))
                st.session_state["valor_total_fatura"] = float(dados_fatura.get("valor_total_fatura", 0.0) or 0.0)
                st.session_state["nome_fatura_atual"] = fatura_file.name

            # Etapa 2: Leitura e Perícia das Canhotas
            with st.spinner(f"Auditando lote de {len(canhotas_files)} canhotas..."):
                canhotas_processadas = []
                lista_referencia_prompt = "\n".join(f"- {nome}" for nome in colaboradores_ativos)
                barra = st.progress(0.0, text="Iniciando auditoria das canhotas...")

                for idx_c, c_file in enumerate(canhotas_files):
                    barra.progress(idx_c / len(canhotas_files), text=f"Auditando {c_file.name} ({idx_c + 1}/{len(canhotas_files)})...")
                    c_file.seek(0)
                    if c_file.type == "application/pdf":
                        c_contents = [types.Part.from_bytes(data=c_file.read(), mime_type="application/pdf")]
                        imagem_preview = None
                    else:
                        img = Image.open(c_file)
                        c_contents = [img]
                        imagem_preview = img

                    prompt_leitura = f"""
                    Analise esta canhota da "LIECO LAVANDERIA INDUSTRIAL" focando EXCLUSIVAMENTE na estrutura da tabela e na identificação do signatário.
                    Ignore número de controle (Nº), data, horário e código SPT/OS.

1. QUANTIDADE (COLUNA "QUANT." + COLUNA "DESCRIÇÃO" À DIREITA):
  - Cada linha possui uma quantidade na coluna "QUANT." associada diretamente à descrição à direita ("Macacão Brim", "Calça Brim", "Camisa Brim", "Camisa", "Costura", "T. Velcro", "T. Zíper").
  - Números costumam vir com zero à esquerda (ex.: "01" = 1, "02" = 2, "04" = 4).
  - REGRA ANTI-RUÍDO: Um traço vertical contínuo riscando linhas vazias na coluna "QUANT." é apenas anulação de espaço em branco (0). Nunca o conte como "1".
  - Leia também o valor numérico na linha "TOTAL DE PEÇAS".

2. IDENTIFICAÇÃO DO COLABORADOR:
- Leia o campo "Colaborador:" e também a assinatura sobre "Cliente" (canto inferior direito ou deslocada na linha "TOTAL DE PEÇAS").
  - Associe ao nome mais compatível da relação oficial abaixo ou retorne "N/A".

                    RELAÇÃO OFICIAL DE COLABORADORES (BASE DE GABARITOS):
                    {lista_referencia_prompt}

                    Responda exclusivamente no formato JSON estrito:
                    {{
                        "colaborador": "NOME DO COLABORADOR OU N/A",
                        "assinatura_cliente_texto": "NOME LIDO NA ASSINATURA CLIENTE OU N/A",
                        "itens_lidos": [
                            {{"descricao": "Macacão Brim", "quantidade": 0}}
                        ],
                        "total_pecas_linha": 0,
                        "quantidade": 0
                    }}
                    """
                    res_leitura = processar_com_fallback(client, prompt_leitura, c_contents)

                    nome_lido = res_leitura.get("colaborador", "N/A")
                    ass_cliente = res_leitura.get("assinatura_cliente_texto", "N/A")
                    colaborador_oficial = identificar_colaborador([nome_lido, ass_cliente], mapa_gabaritos)

                    itens_lidos = res_leitura.get("itens_lidos", []) or []
                    soma_itens = sum(int(i.get("quantidade", 0)) for i in itens_lidos if isinstance(i, dict))
                    total_linha = int(res_leitura.get("total_pecas_linha", 0))
                    qtd_raw = int(res_leitura.get("quantidade", 0))

                    # Prioriza TOTAL DE PEÇAS quando informado; senão soma linhas; senão campo quantidade
                    if total_linha > 0:
                        qtd_item = total_linha
                    elif soma_itens > 0:
                        qtd_item = soma_itens
                    elif qtd_raw > 0:
                        qtd_item = qtd_raw
                    else:
                        qtd_item = 1

                    itens_formatados = ", ".join(
                        f"{int(i.get('quantidade', 0))}x {i.get('descricao', '').strip()}"
                        for i in itens_lidos
                        if isinstance(i, dict) and int(i.get("quantidade", 0)) > 0
                    ) or f"{qtd_item}x Total de Peças"

                    score_ia = 0
                    status_ia = "INVALIDADO"
                    detalhe_grafotecnico = "Colaborador não identificado ou sem imagem de referência na pasta /gabaritos."
                    gabarito_path = None

                    if colaborador_oficial and colaborador_oficial in mapa_gabaritos:
                        gabarito_path = mapa_gabaritos[colaborador_oficial]
                        if os.path.exists(gabarito_path):
                            gabarito_img = Image.open(gabarito_path)

                            prompt_grafotecnico = f"""
                            Você é um perito grafotécnico automatizado.
                            Compare a ASSINATURA manuscrita do cliente na canhota (normalmente sobre "Cliente" no canto inferior direito, mas aceite também se estiver deslocada na linha "TOTAL DE PEÇAS") com a ASSINATURA DO GABARITO DE REFERÊNCIA (segunda imagem).
                            Ignore a rubrica sobre "Lieco" (canto inferior esquerdo).

                            Colaborador de referência: {colaborador_oficial}

                            DEFINA "score_confianca" DE 0 A 100 COM BASE NA ESTRUTURA MORFOLÓGICA:
- 90 a 100: Mesma estrutura, proporção, inclinação e formação das letras do mesmo punho escritor (100 apenas quando a correspondência é plena e nítida).
- 75 a 89: Mesmo punho escritor com variações naturais de pressa, espaço, caneta ou iluminação/foto.
- 40 a 74: Semelhança parcial, abreviação, borrão ou dúvida que exige revisão humana.
- 1 a 39: Divergência acentuada de traçado/caligrafia em relação ao gabarito.
- 0: Ausência de assinatura do cliente ou assinatura claramente de outra pessoa.

                            Responda exclusivamente em JSON estrito:
                            {{
                                "score_confianca": 0,
                                "justificativa": "resumo objetivo dos traços e convergências/divergências observadas"
                            }}
                            """
                            res_grafo = processar_com_fallback(client, prompt_grafotecnico, c_contents + [gabarito_img])
                            score_ia = max(0, min(100, int(res_grafo.get("score_confianca", 0))))
                            status_ia = classificar_por_score(score_ia)
                            detalhe_grafotecnico = res_grafo.get("justificativa", "")

                    canhotas_processadas.append({
                        "id": f"canhota_{idx_c}_{c_file.name}",
                        "nome_arquivo": c_file.name,
                        "colaborador_lido": nome_lido if ass_cliente in {"", "N/A", None} else f"{nome_lido} ({ass_cliente})",
                        "colaborador_oficial": colaborador_oficial if colaborador_oficial else "NÃO CADASTRADO",
                        "quantidade_ia": qtd_item,
                        "quantidade_final": qtd_item,
                        "quantidade": qtd_item,
                        "alterado_manual_qtd": False,
                        "itens_resumo": itens_formatados,
                        "score_ia": score_ia,
                        "status_ia": status_ia,
                        "status_final": status_ia,
                        "decisao_manual": None,
                        "timestamp_override": None,
                        "detalhe_grafotecnico": detalhe_grafotecnico,
                        "imagem_original": imagem_preview,
                        "gabarito_path": gabarito_path
                    })

                barra.progress(1.0, text="Auditoria concluída.")
                st.session_state["resultados_auditoria"] = canhotas_processadas

        except Exception as e:
            st.error("Erro durante a execução da auditoria:")
            st.code(str(e))

# Renderização do Painel (com recálculo automático após decisão manual ou edição de quantidade)
if st.session_state["resultados_auditoria"] is not None:
    canhotas_processadas = st.session_state["resultados_auditoria"]
    total_exigido_fatura = st.session_state["total_exigido_fatura"]
    valor_total_fatura = st.session_state["valor_total_fatura"]
    nome_fatura_atual = st.session_state["nome_fatura_atual"]

    total_auditado = sum(
        int(item["quantidade_final"]) for item in canhotas_processadas if item["status_final"] == "VALIDADO"
    )
    qtd_pendentes = sum(
        1 for item in canhotas_processadas if item["status_final"] == "REQUER_ATENCAO"
    )
    diferenca = total_auditado - total_exigido_fatura

    st.divider()
    col_titulo, col_exp_json, col_exp_csv = st.columns([6, 2, 2])
    with col_titulo:
        st.subheader("📊 Painel de Conciliação Financeira e Operacional")

    payload_export = montar_payload_exportacao(
        canhotas_processadas, total_exigido_fatura, valor_total_fatura, nome_fatura_atual
    )
    stamp_arq = datetime.now().strftime("%Y%m%d_%H%M%S")

    with col_exp_json:
        st.download_button(
            "📄 Exportar Log (JSON)",
            data=json.dumps(payload_export, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"auditoria_canhotas_{stamp_arq}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_exp_csv:
        df_export = pd.DataFrame(payload_export["itens"])
        st.download_button(
            "📊 Exportar Log (CSV)",
            data=df_export.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"auditoria_canhotas_{stamp_arq}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Exigido (Fatura)", f"{total_exigido_fatura} un")
    m2.metric("Total Validado (Canhotas)", f"{total_auditado} un", delta=f"{diferenca} un vs Fatura")

    if qtd_pendentes > 0:
        m3.warning(f"🟡 {qtd_pendentes} canhota(s) em 'Requer Atenção' aguardando confirmação.")
    elif diferenca == 0:
        m3.success("✅ AUDITORIA CONFORMADA (100% BATEU)")
    elif diferenca > 0:
        m3.warning(f"⚠️ ATENÇÃO: Excesso de {diferenca} itens nas canhotas.")
    else:
        m3.error(f"❌ DIVERGÊNCIA: Faltam {abs(diferenca)} itens comprovados.")

    st.divider()
    st.subheader("👥 Relação de Colaboradores Auditados")

    df_canhotas = pd.DataFrame(canhotas_processadas)

    for colab, group in df_canhotas.groupby("colaborador_oficial"):
        qtd_total_colab = int(group["quantidade_final"].sum())
        media_score = int(round(group["score_ia"].mean()))
        statuses = set(group["status_final"])
        teve_ajuste_qtd = bool(group["alterado_manual_qtd"].any())

        c_nome, c_qtd, c_status, c_acao = st.columns([3, 2, 2.5, 2])

        c_nome.write(f"**{colab}**")
        sufixo_qtd = " *(ajust.)*" if teve_ajuste_qtd else ""
        c_qtd.write(f"**{qtd_total_colab}** item(ns){sufixo_qtd}")

        if statuses == {"VALIDADO"}:
            c_status.markdown(f"🟢 **Validações OK ({media_score}%)**")
        elif statuses == {"INVALIDADO"}:
            c_status.markdown(f"🔴 **Invalidado ({media_score}%)**")
        else:
            c_status.markdown(f"🟡 **Requer Atenção ({media_score}%)**")

        with c_acao:
            with st.popover("🔍 Ver Evidências"):
                st.markdown(f"### Detalhes de Auditoria — {colab}")
                for _, row in group.iterrows():
                    real_idx = next(
                        i for i, item in enumerate(st.session_state["resultados_auditoria"])
                        if item["id"] == row["id"]
                    )
                    item_atual = st.session_state["resultados_auditoria"][real_idx]

                    st.write(
                        f"**Canhota:** `{item_atual['nome_arquivo']}` | "
                        f"**Qtd Final:** {item_atual['quantidade_final']} "
                        f"(IA: {item_atual['quantidade_ia']}) | {item_atual['itens_resumo']}"
                    )

                    # Faixa compacta de edição de quantidade (acima do parecer)
                    q_col1, q_col2 = st.columns([3, 1])
                    with q_col1:
                        nova_qtd = st.number_input(
                            "Qtd corrigida",
                            min_value=0,
                            max_value=999,
                            step=1,
                            value=int(item_atual["quantidade_final"]),
                            key=f"qtd_input_{item_atual['id']}",
                            label_visibility="collapsed",
                        )
                    with q_col2:
                        if st.button("Salvar Qtd", key=f"salvar_qtd_{item_atual['id']}", use_container_width=True):
                            registrar_override(real_idx, quantidade_final=nova_qtd)
                            st.rerun()

                    badge = {
                        "VALIDADO": f"🟢 Validado ({item_atual['score_ia']}%)",
                        "REQUER_ATENCAO": f"🟡 Requer Atenção ({item_atual['score_ia']}%)",
                        "INVALIDADO": f"🔴 Invalidado ({item_atual['score_ia']}%)"
                    }[item_atual["status_final"]]

                    obs_decisao = f" *(Manual: {item_atual['decisao_manual']})*" if item_atual["decisao_manual"] else " *(Automático IA)*"
                    st.markdown(f"**Status:** {badge}{obs_decisao}")
                    st.caption(f"**Parecer:** {item_atual['detalhe_grafotecnico']}")

                    sub_col1, sub_col2 = st.columns(2)
                    with sub_col1:
                        if item_atual["imagem_original"]:
                            st.image(item_atual["imagem_original"], caption="Canhota Processada", use_container_width=True)
                        else:
                            st.info("Documento em formato PDF.")
                    with sub_col2:
                        if item_atual["gabarito_path"]:
                            st.image(item_atual["gabarito_path"], caption="Gabarito de Assinatura", use_container_width=True)
                        else:
                            st.warning("Gabarito não cadastrado.")

                    b_col1, b_col2 = st.columns(2)
                    with b_col1:
                        if st.button("✅ Confirmar Validação", key=f"conf_val_{item_atual['id']}", type="primary", use_container_width=True):
                            registrar_override(real_idx, status_final="VALIDADO", decisao_manual="VALIDADO")
                            st.rerun()
                    with b_col2:
                        if st.button("❌ Confirmar Invalidação", key=f"conf_inv_{item_atual['id']}", use_container_width=True):
                            registrar_override(real_idx, status_final="INVALIDADO", decisao_manual="INVALIDADO")
                            st.rerun()

                    st.divider()
