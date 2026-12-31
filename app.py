from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import io
import json
import os
import re
import time
import unicodedata

from google import genai
from google.genai import types
import pandas as pd
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
import streamlit as st

st.set_page_config(page_title="Auditoria de Canhotas v2.4", layout="wide")
st.title("🛡️ Painel de Auditoria Operacional e Grafotécnica")

api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("Chave GEMINI_API_KEY não encontrada nos Secrets do Streamlit.")
    st.stop()

client = genai.Client(api_key=api_key)

PASTA_GABARITOS = "gabaritos"
EXTENSOES_IMAGEM = (".jpg", ".jpeg", ".png", ".webp")
MAX_LADO_IMAGEM = 1600
MAX_BYTES_IMAGEM = 900 * 1024
MAX_WORKERS_LOTE = 2

# Faixas calibradas de confiança grafotécnica (0% a 100%)
LIMIAR_VALIDADO = 80   # >= 80%: Validado (verde)
LIMIAR_ATENCAO = 40    # 40% a 79%: Requer Atenção (amarelo) | < 40%: Invalidado (vermelho)


class SchemaFatura(BaseModel):
    quantidade_total_faturada: int = Field(default=0)
    valor_total_fatura: float = Field(default=0.0)


class ItemCanhota(BaseModel):
    descricao: str = Field(default="")
    quantidade: int = Field(default=0)


class SchemaLeituraCanhota(BaseModel):
    colaborador: str = Field(default="N/A")
    assinatura_cliente_texto: str = Field(default="N/A")
    texto_quant_linhas: list[str] = Field(default_factory=list)
    texto_total_pecas: str = Field(default="")
    itens_lidos: list[ItemCanhota] = Field(default_factory=list)
    total_pecas_linha: int = Field(default=0)
    quantidade: int = Field(default=0)


class SchemaGrafotecnico(BaseModel):
    score_confianca: int = Field(default=0, ge=0, le=100)
    justificativa: str = Field(default="")


def normalizar_texto_base(texto):
    if not texto:
        return ""
    texto_norm = unicodedata.normalize("NFD", str(texto)).encode("ascii", "ignore").decode("utf-8")
    texto_limpo = re.sub(r"[^A-Z0-9 ]", " ", texto_norm.upper().strip())
    return re.sub(r"\s+", " ", texto_limpo).strip()


def assinatura_pasta_gabaritos(pasta=PASTA_GABARITOS):
    if not os.path.isdir(pasta):
        return ()
    assinatura = []
    for arquivo in sorted(os.listdir(pasta)):
        caminho = os.path.join(pasta, arquivo)
        if not os.path.isfile(caminho):
            continue
        _, ext = os.path.splitext(arquivo)
        if ext.lower() not in EXTENSOES_IMAGEM:
            continue
        st_info = os.stat(caminho)
        assinatura.append((arquivo, st_info.st_size, st_info.st_mtime_ns))
    return tuple(assinatura)


@st.cache_resource(show_spinner=False)
def carregar_gabaritos_cacheados(pasta, assinatura_arquivos):
    """
    Cacheia os caminhos e imagens PIL em memória, invalidando automaticamente
    quando qualquer arquivo em /gabaritos é adicionado, alterado ou removido.
    Suporta 1 amostra principal + amostras extras (ex.: NOME__02.jpg) por colaborador.
    """
    mapa_caminhos = {}
    mapa_amostras = {}
    mapa_imagens = {}

    if not assinatura_arquivos or not os.path.isdir(pasta):
        return mapa_caminhos, mapa_amostras, mapa_imagens

    for arquivo, _, _ in assinatura_arquivos:
        caminho = os.path.join(pasta, arquivo)
        nome_sem_ext, _ = os.path.splitext(arquivo)
        nome_base_raw = re.split(r"__|_AMOSTRA_|_VAR_", nome_sem_ext, maxsplit=1)[0]
        nome_oficial = normalizar_texto_base(nome_base_raw.replace("_", " "))
        if not nome_oficial:
            continue

        mapa_amostras.setdefault(nome_oficial, []).append(caminho)
        if nome_oficial not in mapa_caminhos:
            mapa_caminhos[nome_oficial] = caminho

        try:
            with Image.open(caminho) as im:
                im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                im_rgb.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im_rgb.save(buf, format="JPEG", quality=88, optimize=True)
                mapa_imagens[caminho] = buf.getvalue()
        except Exception:
            continue

    return mapa_caminhos, mapa_amostras, mapa_imagens


def identificar_colaborador(candidatos_texto, mapa_gabaritos):
    if isinstance(candidatos_texto, str):
        candidatos_texto = [candidatos_texto]

    textos_validos = []
    for t in candidatos_texto or []:
        norm = normalizar_texto_base(t)
        if norm and norm not in {"N A", "NA", "DESCONHECIDO", "NONE", "ILEGIVEL"}:
            textos_validos.append(norm)

    if not textos_validos:
        return None

    for norm in textos_validos:
        if norm in mapa_gabaritos:
            return norm

    for norm in textos_validos:
        matches = [colab for colab in mapa_gabaritos.keys() if norm in colab or colab in norm]
        if len(matches) == 1:
            return matches[0]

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


def preparacao_imagem_condicional(raw_bytes, mime_type):
    """
    Aplica normalização EXIF e teto condicional apenas quando excede limites.
    Retorna (part_completa, part_faixa_assinatura, part_roi_quant, imagem_preview_bytes).
    """
    if mime_type == "application/pdf":
        part = types.Part.from_bytes(data=raw_bytes, mime_type="application/pdf")
        return part, part, part, None

    with Image.open(io.BytesIO(raw_bytes)) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
        w, h = img.size
        maior_lado = max(w, h)
        redimensionou = maior_lado > MAX_LADO_IMAGEM or len(raw_bytes) > MAX_BYTES_IMAGEM

        if redimensionou:
            img_proc = img.copy()
            img_proc.thumbnail((MAX_LADO_IMAGEM, MAX_LADO_IMAGEM), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img_proc.save(buf, format="JPEG", quality=88, optimize=True)
            bytes_proc = buf.getvalue()
        else:
            img_proc = img
            bytes_proc = raw_bytes

        # Faixa inferior ampla (cobre assinatura em "Cliente" e eventual deslocamento em "TOTAL DE PEÇAS")
        top_y = int(img_proc.height * 0.45)
        roi_ass = img_proc.crop((0, top_y, img_proc.width, img_proc.height))
        buf_roi = io.BytesIO()
        roi_ass.save(buf_roi, format="JPEG", quality=90, optimize=True)

        # Recorte automático proporcional da coluna QUANT. + DESCRIÇÃO + TOTAL DE PEÇAS
        roi_quant = img_proc.crop((
            0,
            int(img_proc.height * 0.28),
            int(img_proc.width * 0.62),
            int(img_proc.height * 0.85),
        ))
        buf_quant = io.BytesIO()
        roi_quant.save(buf_quant, format="JPEG", quality=92, optimize=True)

        mime_proc = "image/jpeg" if redimensionou else (mime_type or "image/jpeg")
        part_full = types.Part.from_bytes(data=bytes_proc, mime_type=mime_proc)
        part_roi = types.Part.from_bytes(data=buf_roi.getvalue(), mime_type="image/jpeg")
        part_quant = types.Part.from_bytes(data=buf_quant.getvalue(), mime_type="image/jpeg")

        buf_prev = io.BytesIO()
        img_prev = img_proc.copy()
        img_prev.thumbnail((900, 900), Image.Resampling.LANCZOS)
        img_prev.save(buf_prev, format="JPEG", quality=82, optimize=True)
        return part_full, part_roi, part_quant, buf_prev.getvalue()


@st.cache_data(ttl=3600, show_spinner=False)
def obter_modelos_candidatos_cacheados(_client):
    modelos_prioritarios = [
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
    ]
    try:
        detectados = []
        for m in _client.models.list():
            nome = (getattr(m, "name", "") or getattr(m, "model_id", "")).replace("models/", "")
            methods = getattr(m, "supported_generation_methods", []) or getattr(m, "supported_actions", [])
            if (not methods or "generateContent" in str(methods)) and "gemini" in nome and nome not in detectados:
                detectados.append(nome)
        return detectados + [m for m in modelos_prioritarios if m not in detectados]
    except Exception:
        return modelos_prioritarios


def chamar_gemini_estruturado(client, prompt, contents, schema_cls):
    modelos = obter_modelos_candidatos_cacheados(client)
    erros = []

    for modelo in modelos:
        for tentativa in range(3):
            try:
                resp = client.models.generate_content(
                    model=modelo,
                    contents=[prompt] + contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        temperature=0.0,
                    ),
                )
                if getattr(resp, "parsed", None) is not None:
                    return resp.parsed.model_dump()
                texto = re.sub(r"^```json\s*|\s*```$", "", (resp.text or "").strip(), flags=re.MULTILINE)
                return schema_cls.model_validate(json.loads(texto)).model_dump()
            except Exception as err:
                msg = str(err)
                erros.append(f"[{modelo}] {msg}")
                if any(code in msg for code in ("429", "503", "RESOURCE_EXHAUSTED")):
                    espera = (2 ** tentativa) + (0.25 * (tentativa + 1))
                    time.sleep(espera)
                    continue
                if "404" in msg or "NOT_FOUND" in msg:
                    break
                break
    raise RuntimeError("Falha na API Gemini:\n" + "\n".join(erros))


def parse_literal_inteiro(texto_literal, fallback_int):
    raw = str(texto_literal or "").strip()
    if not raw or raw in {"|", "/", "-", "\\", "—"}:
        return max(0, int(fallback_int or 0)), False
    limpo = re.sub(r"[^0-9]", "", raw)
    if limpo:
        # Evita inversão clássica de zero à esquerda em "01" / "02" / "03" / "04" / "05"
        if len(limpo) == 2 and limpo.endswith("0") and limpo[0] in {"1", "2", "3", "4", "5"}:
            return int(limpo[0]), False
        return int(limpo), True
    return max(0, int(fallback_int or 0)), False


def calcular_score_ocr(itens_lidos, total_linha, qtd_final, literal_ok, conflito_aritmetico):
    score = 95 if literal_ok else 60
    if conflito_aritmetico:
        score = min(score, 45)
    linhas_com_qtd = sum(1 for i in (itens_lidos or []) if int(i.get("quantidade", 0)) > 0)
    if linhas_com_qtd <= 1 and qtd_final >= 5 and total_linha >= 5:
        score = min(score, 55)
    return max(0, min(100, score))


def conciliar_quantidade_deterministica(itens_lidos, total_linha, qtd_raw, texto_total_pecas=""):
    soma_itens = sum(max(0, int(i.get("quantidade", 0))) for i in itens_lidos if isinstance(i, dict))
    total_linha = max(0, int(total_linha or 0))
    qtd_raw = max(0, int(qtd_raw or 0))

    qtd_lit, lit_ok = parse_literal_inteiro(texto_total_pecas, total_linha)

    conflito_aritmetico = False
    if soma_itens > 0 and total_linha > 0 and soma_itens != total_linha:
        conflito_aritmetico = True
    if lit_ok and total_linha > 0 and qtd_lit != total_linha:
        conflito_aritmetico = True

    if lit_ok and qtd_lit > 0:
        qtd_base = qtd_lit
    elif total_linha > 0:
        qtd_base = total_linha
    elif soma_itens > 0:
        qtd_base = soma_itens
    elif qtd_raw > 0:
        qtd_base = qtd_raw
    else:
        qtd_base = 0

    sem_leitura = (qtd_base == 0 and not itens_lidos)
    score_ocr = calcular_score_ocr(itens_lidos, total_linha, qtd_base, lit_ok, conflito_aritmetico)
    return qtd_base, soma_itens, conflito_aritmetico, sem_leitura, score_ocr, lit_ok


def auditar_uma_canhota(idx_c, arquivo_info, lista_referencia_prompt, mapa_caminhos, mapa_amostras, mapa_imagens):
    nome_arquivo, mime_type, raw_bytes = arquivo_info
    part_full, part_roi, part_quant, preview_bytes = preparacao_imagem_condicional(raw_bytes, mime_type)

    prompt_leitura = f"""
    Analise esta canhota da "LIECO LAVANDERIA INDUSTRIAL" focando EXCLUSIVAMENTE na estrutura da tabela e na identificação do signatário.
    Ignore número de controle (Nº), data, horário e código SPT/OS.

    ATENÇÃO AOS ERROS FREQUENTES:
    - Leia os dígitos SEMPRE da esquerda para a direita: "01" significa 1 (NUNCA 10).
    - O número 1 manuscrito costuma ter base reta ou perna inclinada; jamais confunda com "5".
    - Ignore completamente qualquer número fora da coluna QUANT. e da linha TOTAL DE PEÇAS (como SPT 05, Nº ou Data).
    - Um traço vertical contínuo atravessando linhas vazias vale 0 (nunca conte como 1).

    1. QUANTIDADE (COLUNA "QUANT." + COLUNA "DESCRIÇÃO" À DIREITA):
       - Preencha "texto_quant_linhas" com o texto literal manuscrito em cada linha.
       - Preencha "texto_total_pecas" com o texto literal da linha "TOTAL DE PEÇAS" (ex.: "01").
    2. IDENTIFICAÇÃO DO COLABORADOR:
       - Leia "Colaborador:" e a assinatura sobre "Cliente" (ou deslocada em "TOTAL DE PEÇAS").

    RELAÇÃO OFICIAL DE COLABORADORES:
    {lista_referencia_prompt}
    """
    contents_leitura = [part_full] if mime_type == "application/pdf" else [part_quant, part_full]
    res_leitura = chamar_gemini_estruturado(client, prompt_leitura, contents_leitura, SchemaLeituraCanhota)

    nome_lido = res_leitura.get("colaborador", "N/A")
    ass_cliente = res_leitura.get("assinatura_cliente_texto", "N/A")
    colaborador_oficial = identificar_colaborador([nome_lido, ass_cliente], mapa_caminhos)

    itens_lidos = res_leitura.get("itens_lidos", []) or []
    texto_total_pecas = res_leitura.get("texto_total_pecas", "")
    qtd_base, soma_itens, conflito_aritmetico, sem_leitura, score_ocr, lit_ok = conciliar_quantidade_deterministica(
        itens_lidos,
        res_leitura.get("total_pecas_linha", 0),
        res_leitura.get("quantidade", 0),
        texto_total_pecas=texto_total_pecas,
    )

    # Micro-rechecagem focada no recorte QUANT. apenas se houver dúvida/conflito numérico
    if mime_type != "application/pdf" and (conflito_aritmetico or not lit_ok or sem_leitura):
        try:
            prompt_recheck = (
                "Releia APENAS a coluna QUANT. e a linha TOTAL DE PEÇAS desta canhota. "
                "Informe o texto literal manuscrito (ex.: '01' = 1, traço vertical = 0, ignore SPT/Nº/Data)."
            )
            res_recheck = chamar_gemini_estruturado(client, prompt_recheck, [part_quant], SchemaLeituraCanhota)
            qtd_2, soma_2, conflito_2, sem_2, score_2, lit_2 = conciliar_quantidade_deterministica(
                res_recheck.get("itens_lidos", []) or itens_lidos,
                res_recheck.get("total_pecas_linha", 0),
                res_recheck.get("quantidade", 0),
                texto_total_pecas=res_recheck.get("texto_total_pecas", ""),
            )
            if lit_2 and (not lit_ok or score_2 > score_ocr):
                qtd_base, soma_itens, conflito_aritmetico, sem_leitura, score_ocr, lit_ok = (
                    qtd_2, soma_2, conflito_2, sem_2, score_2, lit_2
                )
                itens_lidos = res_recheck.get("itens_lidos", []) or itens_lidos
        except Exception:
            pass

    itens_formatados = ", ".join(
        f"{int(i.get('quantidade', 0))}x {str(i.get('descricao', '')).strip()}"
        for i in itens_lidos
        if isinstance(i, dict) and int(i.get("quantidade", 0)) > 0
    ) or f"{qtd_base}x Total de Peças"

    score_grafo = 0
    status_ia = "INVALIDADO"
    detalhe_grafotecnico = "Colaborador não identificado ou sem imagem de referência na pasta /gabaritos."
    gabarito_path = None

    if colaborador_oficial and colaborador_oficial in mapa_amostras:
        amostras = mapa_amostras[colaborador_oficial]
        gabarito_path = mapa_caminhos.get(colaborador_oficial)
        amostra_principal = amostras[0]
        bytes_gab_1 = mapa_imagens.get(amostra_principal)

        if bytes_gab_1:
            part_gab_1 = types.Part.from_bytes(data=bytes_gab_1, mime_type="image/jpeg")
            prompt_grafo = f"""
            Você é um perito grafotécnico automatizado.
            Compare a assinatura do cliente na canhota (faixa inferior, incluindo possível deslocamento em TOTAL DE PEÇAS)
            com a assinatura de referência de {colaborador_oficial}. Ignore a rubrica sobre "Lieco".
            0: ausência/outra pessoa | 1-39: divergência acentuada | 40-79: dúvida/abreviação/borrão | 80-100: mesmo punho.
            """
            res_grafo = chamar_gemini_estruturado(
                client, prompt_grafo, [part_roi, part_gab_1], SchemaGrafotecnico
            )
            score_grafo = max(0, min(100, int(res_grafo.get("score_confianca", 0))))
            detalhe_grafotecnico = res_grafo.get("justificativa", "")

            # Cascata 1 -> 3: aciona amostras extras apenas na zona cinzenta ou com conflito aritmético
            extras_bytes = [mapa_imagens[p] for p in amostras[1:3] if p in mapa_imagens]
            if extras_bytes and (LIMIAR_ATENCAO <= score_grafo < LIMIAR_VALIDADO or conflito_aritmetico):
                parts_extras = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in extras_bytes]
                res_grafo_2 = chamar_gemini_estruturado(
                    client,
                    prompt_grafo + "\nConsidere todas as amostras de referência fornecidas para reduzir falsos negativos.",
                    [part_full, part_gab_1] + parts_extras,
                    SchemaGrafotecnico,
                )
                score_2 = max(0, min(100, int(res_grafo_2.get("score_confianca", score_grafo))))
                if score_2 > score_grafo:
                    score_grafo = score_2
                    detalhe_grafotecnico = f"[Cascata 1→3] {res_grafo_2.get('justificativa', detalhe_grafotecnico)}"

    # Confiança composta: o elo mais fraco (assinatura vs. OCR numérico) governa o status
    score_combinado = min(score_grafo, score_ocr) if colaborador_oficial else 0
    status_ia = classificar_por_score(score_combinado)

    if conflito_aritmetico or sem_leitura or score_ocr < LIMIAR_VALIDADO:
        if colaborador_oficial:
            status_ia = "REQUER_ATENCAO"
        motivos = []
        if conflito_aritmetico:
            motivos.append(f"Conflito aritmético: soma linhas={soma_itens} vs TOTAL DE PEÇAS={res_leitura.get('total_pecas_linha', 0)}.")
        if sem_leitura:
            motivos.append("Leitura numérica vazia/ambígua.")
        if score_ocr < LIMIAR_VALIDADO:
            motivos.append(f"OCR numérico em revisão (score_ocr={score_ocr}%, ass={score_grafo}%, lit='{texto_total_pecas}').")
        detalhe_grafotecnico = f"{detalhe_grafotecnico} | {' '.join(motivos)}"

    return {
        "id": f"canhota_{idx_c}_{nome_arquivo}",
        "nome_arquivo": nome_arquivo,
        "colaborador_lido": nome_lido if ass_cliente in {"", "N/A", None} else f"{nome_lido} ({ass_cliente})",
        "colaborador_oficial": colaborador_oficial if colaborador_oficial else "NÃO CADASTRADO",
        "quantidade_ia": qtd_base,
        "quantidade_final": qtd_base,
        "quantidade": qtd_base,
        "alterado_manual_qtd": False,
        "itens_resumo": itens_formatados,
        "score_ia": score_combinado,
        "score_grafotecnico": score_grafo,
        "score_ocr": score_ocr,
        "status_ia": status_ia,
        "status_final": status_ia,
        "decisao_manual": None,
        "timestamp_override": None,
        "detalhe_grafotecnico": detalhe_grafotecnico,
        "imagem_original": preview_bytes,
        "gabarito_path": gabarito_path,
    }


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
            "score_grafotecnico": int(item.get("score_grafotecnico", item["score_ia"])),
            "score_ocr": int(item.get("score_ocr", 100)),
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


if not isinstance(st.session_state.get("resultados_auditoria"), list):
    st.session_state["resultados_auditoria"] = []
if "total_exigido_fatura" not in st.session_state:
    st.session_state["total_exigido_fatura"] = 0
if "valor_total_fatura" not in st.session_state:
    st.session_state["valor_total_fatura"] = 0.0
if "nome_fatura_atual" not in st.session_state:
    st.session_state["nome_fatura_atual"] = ""

assinatura_gab = assinatura_pasta_gabaritos(PASTA_GABARITOS)
mapa_caminhos, mapa_amostras, mapa_imagens = carregar_gabaritos_cacheados(PASTA_GABARITOS, assinatura_gab)
colaboradores_ativos = sorted(mapa_caminhos.keys())

with st.sidebar:
    st.subheader("📁 Base de Gabaritos Ativa")
    st.caption(f"Pasta monitorada: `{PASTA_GABARITOS}/`")
    st.metric("Colaboradores Detectados", len(colaboradores_ativos))
    if colaboradores_ativos:
        with st.expander("Ver colaboradores carregados"):
            for c in colaboradores_ativos:
                n_amostras = len(mapa_amostras.get(c, []))
                st.write(f"• {c} ({n_amostras} amostra(s))")
    else:
        st.warning("Nenhum gabarito encontrado na pasta.")

    st.divider()
    st.subheader("⚖️ Régua de Confiança")
    st.markdown(
        f"- 🟢 **Validado:** `≥ {LIMIAR_VALIDADO}%`\n"
        f"- 🟡 **Requer Atenção:** `{LIMIAR_ATENCAO}% a {LIMIAR_VALIDADO - 1}%`\n"
        f"- 🔴 **Invalidado:** `< {LIMIAR_ATENCAO}%`"
    )

col1, col2 = st.columns(2)
with col1:
    canhotas_files = st.file_uploader(
        "1. Remessa de Canhotas (50–70 ideal)",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )
with col2:
    fatura_file = st.file_uploader("2. Fatura / Relatório Mensal", type=["pdf", "png", "jpg", "jpeg", "webp"])

acumular_remessa = st.checkbox("Acumular com resultados já auditados nesta sessão", value=True)

if st.button("🚀 Executar Auditoria", type="primary"):
    if not canhotas_files or not fatura_file:
        st.warning("Envie as canhotas e a fatura para iniciar.")
    elif not colaboradores_ativos:
        st.error(f"Nenhuma assinatura de referência encontrada em `{PASTA_GABARITOS}/`.")
    else:
        try:
            with st.spinner("Analisando Fatura e extraindo totais declarados..."):
                fatura_file.seek(0)
                fatura_bytes = fatura_file.read()
                if fatura_file.type == "application/pdf":
                    fatura_contents = [types.Part.from_bytes(data=fatura_bytes, mime_type="application/pdf")]
                else:
                    part_fat, _, _, _ = preparacao_imagem_condicional(fatura_bytes, fatura_file.type or "image/jpeg")
                    fatura_contents = [part_fat]

                prompt_fatura = (
                    "Analise o relatório/fatura mensal e extraia o TOTAL GERAL DE PEÇAS/SERVIÇOS FATURADOS "
                    "(somatório de todas as quantidades de itens do documento) e o valor total."
                )
                dados_fatura = chamar_gemini_estruturado(client, prompt_fatura, fatura_contents, SchemaFatura)
                st.session_state["total_exigido_fatura"] = int(dados_fatura.get("quantidade_total_faturada", 0))
                st.session_state["valor_total_fatura"] = float(dados_fatura.get("valor_total_fatura", 0.0) or 0.0)
                st.session_state["nome_fatura_atual"] = fatura_file.name

            if not acumular_remessa:
                st.session_state["resultados_auditoria"] = []

            existentes_por_nome = {item["nome_arquivo"]: i for i, item in enumerate(st.session_state["resultados_auditoria"])}
            lista_referencia_prompt = "\n".join(f"- {nome}" for nome in colaboradores_ativos)

            payload_arquivos = []
            for idx_c, c_file in enumerate(canhotas_files):
                c_file.seek(0)
                payload_arquivos.append((idx_c, (c_file.name, c_file.type or "image/jpeg", c_file.read())))

            barra = st.progress(0.0, text=f"Auditando remessa ({len(payload_arquivos)} canhotas)...")
            concluidos = 0
            total_lote = len(payload_arquivos)

            with ThreadPoolExecutor(max_workers=MAX_WORKERS_LOTE) as pool:
                futuros = {
                    pool.submit(
                        auditar_uma_canhota,
                        idx_c,
                        arq_info,
                        lista_referencia_prompt,
                        mapa_caminhos,
                        mapa_amostras,
                        mapa_imagens,
                    ): arq_info[0]
                    for idx_c, arq_info in payload_arquivos
                }

                for futuro in as_completed(futuros):
                    resultado = futuro.result()
                    nome_arq = resultado["nome_arquivo"]
                    if nome_arq in existentes_por_nome:
                        st.session_state["resultados_auditoria"][existentes_por_nome[nome_arq]] = resultado
                    else:
                        st.session_state["resultados_auditoria"].append(resultado)
                        existentes_por_nome[nome_arq] = len(st.session_state["resultados_auditoria"]) - 1

                    concluidos += 1
                    barra.progress(concluidos / total_lote, text=f"Concluídas {concluidos}/{total_lote} canhotas...")

            barra.progress(1.0, text="Auditoria da remessa concluída.")

        except Exception as e:
            st.error("Erro durante a execução da auditoria:")
            st.code(str(e))

if st.session_state["resultados_auditoria"]:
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
        media_grafo = int(round(group["score_grafotecnico"].mean())) if "score_grafotecnico" in group else media_score
        media_ocr = int(round(group["score_ocr"].mean())) if "score_ocr" in group else 100
        statuses = set(group["status_final"])
        teve_ajuste_qtd = bool(group["alterado_manual_qtd"].any())

        c_nome, c_qtd, c_status, c_acao = st.columns([3, 2, 2.5, 2])

        c_nome.write(f"**{colab}**")
        sufixo_qtd = " *(ajust.)*" if teve_ajuste_qtd else ""
        c_qtd.write(f"**{qtd_total_colab}** item(ns){sufixo_qtd}")

        if statuses == {"VALIDADO"}:
            c_status.markdown(f"🟢 **Validações OK ({media_score}%)** · `Ass {media_grafo}% / OCR {media_ocr}%`")
        elif statuses == {"INVALIDADO"}:
            c_status.markdown(f"🔴 **Invalidado ({media_score}%)** · `Ass {media_grafo}% / OCR {media_ocr}%`")
        else:
            c_status.markdown(f"🟡 **Requer Atenção ({media_score}%)** · `Ass {media_grafo}% / OCR {media_ocr}%`")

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
                        "INVALIDADO": f"🔴 Invalidado ({item_atual['score_ia']}%)",
                    }[item_atual["status_final"]]

                    obs_decisao = f" *(Manual: {item_atual['decisao_manual']})*" if item_atual["decisao_manual"] else " *(Automático IA)*"
                    st.markdown(
                        f"**Status:** {badge}{obs_decisao} · "
                        f"`Ass: {item_atual.get('score_grafotecnico', item_atual['score_ia'])}% | OCR: {item_atual.get('score_ocr', 100)}%`"
                    )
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
