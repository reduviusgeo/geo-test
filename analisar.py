import argparse
import io
import os
import sqlite3
import sys
import time
import numpy as np
import ollama
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

DB_PATH = "metas.db"
INDICE_PATH = "indice_siglip.npz"
MODELO_OLLAMA_PADRAO = "qwen3-vl:2b"


def extrair_tensor(saida):
    """Compatível com Transformers v4 e v5."""
    if isinstance(saida, torch.Tensor):
        return saida
    if hasattr(saida, "pooler_output") and saida.pooler_output is not None:
        return saida.pooler_output
    if hasattr(saida, "image_embeds") and saida.image_embeds is not None:
        return saida.image_embeds
    if hasattr(saida, "text_embeds") and saida.text_embeds is not None:
        return saida.text_embeds
    return saida[0]


def normalizar(vetor: np.ndarray) -> np.ndarray:
    norma = np.linalg.norm(vetor, axis=-1, keepdims=True)
    return vetor / np.clip(norma, 1e-12, None)


def zscore(valores: np.ndarray, mascara: np.ndarray | None = None) -> np.ndarray:
    """Padroniza scores para que canais com escalas diferentes tenham peso justo."""
    resultado = np.zeros_like(valores, dtype=np.float32)
    if mascara is None:
        mascara = np.ones_like(valores, dtype=bool)
    validos = valores[mascara]
    if validos.size == 0:
        return resultado
    media = float(np.mean(validos))
    desvio = float(np.std(validos))
    if desvio < 1e-8:
        return resultado
    resultado[mascara] = (validos - media) / desvio
    return resultado


def gerar_recortes(img: Image.Image) -> list[Image.Image]:
    """
    Gera a imagem inteira + 5 recortes (4 quadrantes + centro) para o SigLIP
    enxergar detalhes pequenos como postes, placas, bolardos e solo.
    """
    w, h = img.size
    mx, my = w // 2, h // 2
    cx1, cx2 = int(w * 0.2), int(w * 0.8)
    cy1, cy2 = int(h * 0.2), int(h * 0.8)

    return [
        img,                             # 0: cena inteira
        img.crop((0, 0, mx, my)),        # 1: topo-esquerda
        img.crop((mx, 0, w, my)),        # 2: topo-direita
        img.crop((0, my, mx, h)),        # 3: baixo-esquerda
        img.crop((mx, my, w, h)),        # 4: baixo-direita
        img.crop((cx1, cy1, cx2, cy2)),  # 5: centro
    ]


def preparar_imagem_ollama(img: Image.Image, max_lado: int = 1024) -> bytes:
    """Redimensiona prints muito grandes para economizar VRAM e tokens de visão."""
    copia = img.copy()
    copia.thumbnail((max_lado, max_lado))
    buf = io.BytesIO()
    copia.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def carregar_indice_e_metas():
    if not os.path.exists(INDICE_PATH):
        print(f"Erro: arquivo '{INDICE_PATH}' não encontrado. Rode 'python indexar.py' primeiro.")
        sys.exit(1)

    dados = np.load(INDICE_PATH, allow_pickle=False)
    modelo_siglip = str(dados["modelo"])
    ids = dados["ids"]
    emb_texto = dados["emb_texto"]
    emb_imagem = dados["emb_imagem"]
    tem_imagem = dados["tem_imagem"]

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, pais, regiao, categoria, descricao, imagem_local, fonte_url FROM metas")
    por_id = {
        row[0]: {
            "id": row[0],
            "pais": row[1],
            "regiao": row[2],
            "categoria": row[3],
            "descricao": row[4],
            "imagem_local": row[5],
            "fonte_url": row[6],
        }
        for row in cursor.fetchall()
    }
    conn.close()

    metas = [por_id[int(mid)] for mid in ids if int(mid) in por_id]
    return modelo_siglip, metas, emb_texto, emb_imagem, tem_imagem


def chamar_ollama(modelo: str, prompt: str, imagem_bytes: bytes) -> str:
    resp = ollama.chat(
        model=modelo,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [imagem_bytes],
            }
        ],
        options={
            "temperature": 0.4,
            "num_ctx": 3072,
        },
    )
    conteudo = (resp["message"].get("content") or "").strip()
    if not conteudo:
        pensamento = (resp["message"].get("thinking") or "").strip()
        if pensamento:
            return (
                "[Aviso] O modelo atingiu o limite de contexto durante o raciocínio interno.\n"
                "Dica: instale a versão sem thinking ('ollama pull qwen3-vl:2b-instruct') para respostas muito mais rápidas.\n\n"
                f"Trecho do raciocínio:\n{pensamento[-800:]}"
            )
    return conteudo


def descrever_cena_vlm(modelo: str, imagem_bytes: bytes) -> str:
    prompt = (
        "List ONLY concrete, clearly visible GeoGuessr clues in this Street View image in English "
        "(max 8 short bullets): text/language on signs, driving side, road lines, utility poles, "
        "bollards/guardrails, license plates, soil color, vegetation, roofs/architecture. "
        "Do not guess the country."
    )
    return chamar_ollama(modelo, prompt, imagem_bytes)


def verificar_metas_vlm(modelo: str, imagem_bytes: bytes, candidatas: list[dict]) -> str:
    lista_txt = "\n".join(
        f"[{i}] País: {c['pais']} | Meta: {c['descricao']}"
        for i, c in enumerate(candidatas, start=1)
    )

    prompt = (
        "Você é um assistente de GeoGuessr analisando uma imagem de Street View.\n"
        "Abaixo estão metas candidatas do banco de dados local (Plonk It):\n\n"
        f"{lista_txt}\n\n"
        "Responda em português, de forma curta e objetiva:\n"
        "1. **Metas Confirmadas**: liste APENAS as metas [N] cujo detalhe realmente aparece de forma clara na imagem, "
        "explicando onde está o detalhe. Descarte todas as que não estiverem visíveis.\n"
        "2. **Palpite Final**: indique o país mais provável com base nas metas confirmadas e explique em 1-2 frases."
    )
    return chamar_ollama(modelo, prompt, imagem_bytes)


def main():
    parser = argparse.ArgumentParser(
        description="Analisa um print de GeoGuessr usando SigLIP (CPU) + VLM local via Ollama (GPU)."
    )
    parser.add_argument("imagem", help="Caminho da imagem/print para analisar")
    parser.add_argument("--top", type=int, default=10, help="Quantidade de metas candidatas (padrão: 10)")
    parser.add_argument("--modelo", default=MODELO_OLLAMA_PADRAO, help=f"Modelo no Ollama (padrão: {MODELO_OLLAMA_PADRAO})")
    parser.add_argument("--duas-etapas", action="store_true", help="Pede ao VLM uma descrição prévia da cena antes do ranking (mais lento, melhor com modelos -instruct)")
    parser.add_argument("--sem-vlm", action="store_true", help="Roda apenas a busca SigLIP (sem chamar o Ollama)")
    args = parser.parse_args()

    if not os.path.exists(args.imagem):
        print(f"Erro: imagem '{args.imagem}' não encontrada.")
        sys.exit(1)

    t_total = time.time()
    modelo_siglip, metas, emb_texto, emb_imagem, tem_imagem = carregar_indice_e_metas()

    print(f"Carregando SigLIP ({modelo_siglip}) na CPU...")
    processor = AutoProcessor.from_pretrained(modelo_siglip)
    model = AutoModel.from_pretrained(modelo_siglip)
    model.eval()

    # 1. Busca visual por imagem inteira + recortes (SigLIP na CPU)
    t1 = time.time()
    img = Image.open(args.imagem).convert("RGB")
    img_bytes = preparar_imagem_ollama(img)
    recortes = gerar_recortes(img)

    inputs_img = processor(images=recortes, return_tensors="pt")
    with torch.no_grad():
        feats_img = extrair_tensor(model.get_image_features(**inputs_img))
    vecs_img = normalizar(feats_img.cpu().numpy().astype(np.float32))

    # Similaridade imagem -> imagens do banco (cena inteira + melhor recorte)
    sims_img_img = vecs_img @ emb_imagem.T
    bruto_img_img = 0.5 * sims_img_img[0] + 0.5 * np.max(sims_img_img[1:], axis=0)
    z_img_img = zscore(bruto_img_img, mascara=tem_imagem)

    # Similaridade imagem -> descrições do banco (cena inteira + melhor recorte)
    sims_img_txt = vecs_img @ emb_texto.T
    bruto_img_txt = 0.5 * sims_img_txt[0] + 0.5 * np.max(sims_img_txt[1:], axis=0)
    z_img_txt = zscore(bruto_img_txt)
    print(f"[Etapa 1] Busca visual SigLIP concluída em {time.time() - t1:.1f}s.")

    # (Opcional) Descrição prévia via VLM -> busca textual no SigLIP
    if args.duas_etapas and not args.sem_vlm:
        t2 = time.time()
        print(f"[Etapa 1b] Extraindo descrição da cena com {args.modelo}...")
        descricao_cena = descrever_cena_vlm(args.modelo, img_bytes)
        print(f"           Concluído em {time.time() - t2:.1f}s.\n")
        print("--- O que o VLM observou ---")
        print(descricao_cena)
        print("----------------------------\n")

        inputs_desc = processor(
            text=[descricao_cena],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            feat_desc = extrair_tensor(model.get_text_features(**inputs_desc))
        vec_desc = normalizar(feat_desc.cpu().numpy().astype(np.float32))[0]
        z_desc_txt = zscore(emb_texto @ vec_desc)

        score_final = 0.35 * z_img_img + 0.30 * z_img_txt + 0.35 * z_desc_txt
    else:
        score_final = 0.55 * z_img_img + 0.45 * z_img_txt

    # Seleciona Top-K candidatas
    indices_ordenados = np.argsort(score_final)[::-1]
    top_indices = indices_ordenados[: args.top]

    candidatas = []
    print(f"\n=== Top {args.top} Metas Candidatas (SigLIP) ===")
    for rank, idx in enumerate(top_indices, start=1):
        meta = dict(metas[idx])
        meta["score"] = float(score_final[idx])
        candidatas.append(meta)
        resumo = meta["descricao"][:110] + ("..." if len(meta["descricao"]) > 110 else "")
        print(f"  [{rank:2d}] ({meta['pais']:8s}) score={meta['score']:+.2f} | {resumo}")

    # Pontuação resumida por país (média das top 3 metas)
    print("\n=== Pontuação Resumida por País (SigLIP - média das 3 melhores metas) ===")
    scores_por_pais: dict[str, list[float]] = {}
    for idx in indices_ordenados:
        pais = metas[idx]["pais"]
        scores_por_pais.setdefault(pais, []).append(float(score_final[idx]))
    ranking_paises = sorted(
        ((pais, float(np.mean(vals[:3]))) for pais, vals in scores_por_pais.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    for pais, media_top3 in ranking_paises:
        print(f"  - {pais:10s}: {media_top3:+.2f}")

    # 2. Verificação final e explicação via VLM
    if not args.sem_vlm:
        t3 = time.time()
        print(f"\n[Etapa 2] Conferindo metas candidatas na imagem com {args.modelo} (Ollama)...")
        veredito = verificar_metas_vlm(args.modelo, img_bytes, candidatas)
        print(f"          Concluído em {time.time() - t3:.1f}s.\n")
        print("================ ANÁLISE FINAL (VLM) ================")
        print(veredito)
        print("=====================================================")

    print(f"\nTempo total: {time.time() - t_total:.1f}s")


if __name__ == "__main__":
    main()
