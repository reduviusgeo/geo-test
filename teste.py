import requests
from bs4 import BeautifulSoup

url = "https://www.plonkit.net/brazil"
resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
print("Status:", resp.status_code)
print("Tem 'Carnaúba' no HTML?", "Carnaúba" in resp.text)

soup = BeautifulSoup(resp.text, "html.parser")
print("Blocos com o seletor atual:", len(soup.select("div.flex.gap-8.items-start")))
print("Total de tags <p>:", len(soup.select("p")))