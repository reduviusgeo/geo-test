import os
import time
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from database import salvar_meta

BASE_URL = "https://www.plonkit.net"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

ALVOS = [
    {"pais": "Brasil", "url": "https://www.plonkit.net/brazil"},
    {"pais": "Japao", "url": "https://www.plonkit.net/japan"},
    {"pais": "Islandia", "url": "https://www.plonkit.net/iceland"},
]

def baixar_imagem(url_img, pais, indice):
    if not url_img:
        return None

    pasta_pais = os.path.join("imagens", pais.lower())
    os.makedirs(pasta_pais, exist_ok=True)

    extensao = url_img.split(".")[-1].split("?")[0]
    if len(extensao) > 4:
        extensao = "png"

    caminho_local = os.path.join(pasta_pais, f"{pais.lower()}_{indice}.{extensao}")

    try:
        resp = requests.get(url_img, headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            with open(caminho_local, "wb") as f:
                f.write(resp.content)
            return caminho_local
    except Exception as e:
        print(f"Erro ao baixar {url_img}: {e}")
    return None

def coletar_pais(page, pais, url):
    print(f"Coletando {pais}...")
    page.goto(url, wait_until="networkidle")
    page.wait_for_selector("div.flex.gap-8.items-start", timeout=15000)

    html = page.content()
    soup = BeautifulSoup(html, "html.parser")

    blocos = soup.select("div.flex.gap-8.items-start")
    print(f"Encontrados {len(blocos)} blocos em {pais}.")

    for i, bloco in enumerate(blocos):
        tag_desc = bloco.select_one("p")
        tag_img = bloco.select_one("img")
        tag_link = bloco.select_one("a[href]")

        if not tag_desc:
            continue

        descricao = " ".join(tag_desc.get_text().split())
        if not descricao:
            continue

        img_url = None
        if tag_img and tag_img.has_attr("src"):
            img_url = urljoin(BASE_URL, tag_img["src"])

        fonte = tag_link["href"] if tag_link else url
        img_local = baixar_imagem(img_url, pais, i)

        salvar_meta(
            pais=pais,
            regiao=None,
            categoria="Geral",
            descricao=descricao,
            imagem_url=img_url,
            imagem_local=img_local,
            fonte_url=fonte
        )
        time.sleep(0.2)

if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        for alvo in ALVOS:
            coletar_pais(page, alvo["pais"], alvo["url"])
            time.sleep(2)

        browser.close()
    print("Coleta finalizada!")