import re
import unicodedata

# Lista oficial de países/territórios com cobertura no GeoGuessr (ordem alfabética)
PAISES_GEOGUESSR: list[str] = [
    "Alaska",
    "Albania",
    "American Samoa",
    "Andorra",
    "Argentina",
    "Australia",
    "Austria",
    "Azores",
    "Bangladesh",
    "Belarus",
    "Belgium",
    "Bermuda",
    "Bhutan",
    "Bolivia",
    "Bosnia and Herzegovina",
    "Botswana",
    "Brazil",
    "British Indian Ocean Territory",
    "Bulgaria",
    "Cambodia",
    "Canada",
    "Chile",
    "China",
    "Christmas Island",
    "Cocos Islands",
    "Colombia",
    "Costa Rica",
    "Croatia",
    "Curaçao",
    "Cyprus",
    "Czechia",
    "Denmark",
    "Dominican Republic",
    "Ecuador",
    "Egypt",
    "Estonia",
    "Eswatini",
    "Falkland Islands",
    "Faroe Islands",
    "Finland",
    "France",
    "Georgia",
    "Germany",
    "Ghana",
    "Gibraltar",
    "Greece",
    "Greenland",
    "Guam",
    "Guatemala",
    "Hawaii",
    "Hong Kong",
    "Hungary",
    "Iceland",
    "India",
    "Indonesia",
    "Iraq",
    "Ireland",
    "Isle of Man",
    "Israel & the West Bank",
    "Italy",
    "Japan",
    "Jersey",
    "Jordan",
    "Kazakhstan",
    "Kenya",
    "Kosovo",
    "Kyrgyzstan",
    "Laos",
    "Latvia",
    "Lebanon",
    "Lesotho",
    "Liechtenstein",
    "Lithuania",
    "Luxembourg",
    "Macau",
    "Madagascar",
    "Madeira",
    "Malaysia",
    "Mali",
    "Malta",
    "Martinique",
    "Mexico",
    "Monaco",
    "Mongolia",
    "Montenegro",
    "Namibia",
    "Nepal",
    "Netherlands",
    "New Zealand",
    "Nigeria",
    "North Macedonia",
    "Northern Mariana Islands",
    "Norway",
    "Oman",
    "Pakistan",
    "Panama",
    "Paraguay",
    "Peru",
    "Philippines",
    "Pitcairn Islands",
    "Poland",
    "Portugal",
    "Puerto Rico",
    "Qatar",
    "Reunion",
    "Romania",
    "Russia",
    "Rwanda",
    "Saint Pierre and Miquelon",
    "San Marino",
    "São Tomé and Príncipe",
    "Senegal",
    "Serbia",
    "Singapore",
    "Slovakia",
    "Slovenia",
    "South Africa",
    "South Georgia & Sandwich Islands",
    "South Korea",
    "Spain",
    "Sri Lanka",
    "Svalbard",
    "Sweden",
    "Switzerland",
    "Taiwan",
    "Tanzania",
    "Thailand",
    "Tunisia",
    "Turkey",
    "Uganda",
    "Ukraine",
    "United Arab Emirates",
    "United Kingdom",
    "United States of America",
    "Uruguay",
    "US Minor Outlying Islands",
    "US Virgin Islands",
    "Vanuatu",
    "Vietnam",
]

# Ordenação alfabética consistente ignorando acentos (ex.: Curaçao, São Tomé)
PAISES_GEOGUESSR.sort(
    key=lambda s: unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
)

# Categorias padronizadas para o formulário de Adicionar Meta
CATEGORIAS_META: list[str] = [
    "Arquitetura / Telhados",
    "Bolardos / Guardrails",
    "Câmera / Carro do Street View",
    "Estrada / Faixas / Asfalto",
    "Geral",
    "Idioma / Escrita",
    "Placas de Carro",
    "Placas de Trânsito",
    "Postes / Fiação",
    "Solo / Relevo",
    "Vegetação / Árvores",
]

# Mapeamento de códigos para baixar bandeiras (flagcdn.com/w320/{code}.png)
FLAGCDN_CODES: dict[str, str] = {
    "Alaska": "us-ak",
    "Albania": "al",
    "American Samoa": "as",
    "Andorra": "ad",
    "Argentina": "ar",
    "Australia": "au",
    "Austria": "at",
    "Bangladesh": "bd",
    "Belarus": "by",
    "Belgium": "be",
    "Bermuda": "bm",
    "Bhutan": "bt",
    "Bolivia": "bo",
    "Bosnia and Herzegovina": "ba",
    "Botswana": "bw",
    "Brazil": "br",
    "British Indian Ocean Territory": "io",
    "Bulgaria": "bg",
    "Cambodia": "kh",
    "Canada": "ca",
    "Chile": "cl",
    "China": "cn",
    "Christmas Island": "cx",
    "Cocos Islands": "cc",
    "Colombia": "co",
    "Costa Rica": "cr",
    "Croatia": "hr",
    "Curaçao": "cw",
    "Cyprus": "cy",
    "Czechia": "cz",
    "Denmark": "dk",
    "Dominican Republic": "do",
    "Ecuador": "ec",
    "Egypt": "eg",
    "Estonia": "ee",
    "Eswatini": "sz",
    "Falkland Islands": "fk",
    "Faroe Islands": "fo",
    "Finland": "fi",
    "France": "fr",
    "Georgia": "ge",
    "Germany": "de",
    "Ghana": "gh",
    "Gibraltar": "gi",
    "Greece": "gr",
    "Greenland": "gl",
    "Guam": "gu",
    "Guatemala": "gt",
    "Hawaii": "us-hi",
    "Hong Kong": "hk",
    "Hungary": "hu",
    "Iceland": "is",
    "India": "in",
    "Indonesia": "id",
    "Iraq": "iq",
    "Ireland": "ie",
    "Isle of Man": "im",
    "Israel & the West Bank": "il",
    "Italy": "it",
    "Japan": "jp",
    "Jersey": "je",
    "Jordan": "jo",
    "Kazakhstan": "kz",
    "Kenya": "ke",
    "Kosovo": "xk",
    "Kyrgyzstan": "kg",
    "Laos": "la",
    "Latvia": "lv",
    "Lebanon": "lb",
    "Lesotho": "ls",
    "Liechtenstein": "li",
    "Lithuania": "lt",
    "Luxembourg": "lu",
    "Macau": "mo",
    "Madagascar": "mg",
    "Malaysia": "my",
    "Mali": "ml",
    "Malta": "mt",
    "Martinique": "mq",
    "Mexico": "mx",
    "Monaco": "mc",
    "Mongolia": "mn",
    "Montenegro": "me",
    "Namibia": "na",
    "Nepal": "np",
    "Netherlands": "nl",
    "New Zealand": "nz",
    "Nigeria": "ng",
    "North Macedonia": "mk",
    "Northern Mariana Islands": "mp",
    "Norway": "no",
    "Oman": "om",
    "Pakistan": "pk",
    "Panama": "pa",
    "Paraguay": "py",
    "Peru": "pe",
    "Philippines": "ph",
    "Pitcairn Islands": "pn",
    "Poland": "pl",
    "Portugal": "pt",
    "Puerto Rico": "pr",
    "Qatar": "qa",
    "Reunion": "re",
    "Romania": "ro",
    "Russia": "ru",
    "Rwanda": "rw",
    "Saint Pierre and Miquelon": "pm",
    "San Marino": "sm",
    "São Tomé and Príncipe": "st",
    "Senegal": "sn",
    "Serbia": "rs",
    "Singapore": "sg",
    "Slovakia": "sk",
    "Slovenia": "si",
    "South Africa": "za",
    "South Georgia & Sandwich Islands": "gs",
    "South Korea": "kr",
    "Spain": "es",
    "Sri Lanka": "lk",
    "Svalbard": "sj",
    "Sweden": "se",
    "Switzerland": "ch",
    "Taiwan": "tw",
    "Tanzania": "tz",
    "Thailand": "th",
    "Tunisia": "tn",
    "Turkey": "tr",
    "Uganda": "ug",
    "Ukraine": "ua",
    "United Arab Emirates": "ae",
    "United Kingdom": "gb",
    "United States of America": "us",
    "Uruguay": "uy",
    "US Minor Outlying Islands": "um",
    "US Virgin Islands": "vi",
    "Vanuatu": "vu",
    "Vietnam": "vn",
}

# Bandeiras regionais especiais que não estão no ISO-3166-1 do flagcdn
CUSTOM_FLAG_URLS: dict[str, str] = {
    "Azores": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6c/Flag_of_the_Azores.svg/320px-Flag_of_the_Azores.svg.png",
    "Madeira": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a4/Flag_of_Madeira.svg/320px-Flag_of_Madeira.svg.png",
}

# Aliases para unificar nomes em português do metas.db com a lista oficial
ALIASES_PAIS: dict[str, str] = {
    "brasil": "Brazil",
    "japao": "Japan",
    "japão": "Japan",
    "islandia": "Iceland",
    "islândia": "Iceland",
    "alemanha": "Germany",
    "franca": "France",
    "frança": "France",
    "espanha": "Spain",
    "italia": "Italy",
    "itália": "Italy",
    "estados unidos": "United States of America",
    "eua": "United States of America",
    "reino unido": "United Kingdom",
    "coreia do sul": "South Korea",
    "africa do sul": "South Africa",
    "áfrica do sul": "South Africa",
    "nova zelandia": "New Zealand",
    "nova zelândia": "New Zealand",
    "suecia": "Sweden",
    "suécia": "Sweden",
    "noruega": "Norway",
    "finlandia": "Finland",
    "finlândia": "Finland",
    "dinamarca": "Denmark",
    "suica": "Switzerland",
    "suíça": "Switzerland",
    "holanda": "Netherlands",
    "paises baixos": "Netherlands",
    "países baixos": "Netherlands",
    "polonia": "Poland",
    "polônia": "Poland",
    "russia": "Russia",
    "rússia": "Russia",
    "ucrania": "Ukraine",
    "ucrânia": "Ukraine",
    "turquia": "Turkey",
    "grecia": "Greece",
    "grécia": "Greece",
    "mexico": "Mexico",
    "méxico": "Mexico",
    "colombia": "Colombia",
    "colômbia": "Colombia",
    "bolivia": "Bolivia",
    "bolívia": "Bolivia",
    "equador": "Ecuador",
    "uruguai": "Uruguay",
    "paraguai": "Paraguay",
    "australia": "Australia",
    "austrália": "Australia",
    "canada": "Canada",
    "canadá": "Canada",
    "india": "India",
    "índia": "India",
    "indonesia": "Indonesia",
    "indonésia": "Indonesia",
    "tailandia": "Thailand",
    "tailândia": "Thailand",
    "malasia": "Malaysia",
    "malásia": "Malaysia",
    "filipinas": "Philippines",
    "vietna": "Vietnam",
    "vietnã": "Vietnam",
    "singapura": "Singapore",
    "cingapura": "Singapore",
    "acores": "Azores",
    "açores": "Azores",
    "havai": "Hawaii",
    "havaí": "Hawaii",
    "alasca": "Alaska",
}


# Aliases para melhorar cobertura semântica no prompt ensemble do StreetCLIP
ALIASES_PROMPT_CLIP: dict[str, list[str]] = {
    "Czechia": ["Czechia", "Czech Republic"],
    "Israel & the West Bank": ["Israel", "West Bank"],
    "Eswatini": ["Eswatini", "Swaziland"],
    "United States of America": ["United States", "USA"],
    "North Macedonia": ["North Macedonia", "Macedonia"],
    "South Georgia & Sandwich Islands": ["South Georgia", "South Sandwich Islands"],
    "US Minor Outlying Islands": ["Midway Atoll", "Wake Island"],
    "British Indian Ocean Territory": ["Diego Garcia", "Chagos Archipelago"],
}

# Microestados, ilhas raras e territórios ultramarinos (controlados pelo botão ON/OFF na UI)
MICROTERRITORIOS: frozenset[str] = frozenset({
    "American Samoa",
    "Andorra",
    "Azores",
    "Bermuda",
    "British Indian Ocean Territory",
    "Christmas Island",
    "Cocos Islands",
    "Curaçao",
    "Falkland Islands",
    "Faroe Islands",
    "Gibraltar",
    "Greenland",
    "Guam",
    "Isle of Man",
    "Jersey",
    "Liechtenstein",
    "Macau",
    "Madeira",
    "Malta",
    "Martinique",
    "Monaco",
    "Northern Mariana Islands",
    "Pitcairn Islands",
    "Reunion",
    "Saint Pierre and Miquelon",
    "San Marino",
    "São Tomé and Príncipe",
    "South Georgia & Sandwich Islands",
    "Svalbard",
    "US Minor Outlying Islands",
    "US Virgin Islands",
})

# Mapeamento inverso ISO-3166-1 alpha-2 -> nome oficial do GeoGuessr (para GeoCLIP / reverse_geocoder)
ISO2_PARA_PAIS: dict[str, str] = {
    code.upper(): pais
    for pais, code in FLAGCDN_CODES.items()
    if len(code) == 2
}
ISO2_PARA_PAIS["PS"] = "Israel & the West Bank"
ISO2_PARA_PAIS["UK"] = "United Kingdom"


def mapear_coordenada_para_pais(cc: str, admin1: str = "", lat: float = 0.0, lon: float = 0.0) -> str | None:
    """Converte código ISO-2 e região (do reverse_geocoder) para um dos 139 territórios oficiais.

    Trata subterritórios especiais presentes na lista do GeoGuessr como Alaska, Hawaii,
    Azores, Madeira e Svalbard.

    Args:
        cc: Código ISO-3166-1 alpha-2 em maiúsculas ou minúsculas.
        admin1: Nome da divisão administrativa principal retornada pelo geocoder.
        lat: Latitude em graus decimais.
        lon: Longitude em graus decimais.

    Returns:
        Nome oficial presente em `PAISES_GEOGUESSR`, ou None se fora da lista.
    """
    codigo = (cc or "").strip().upper()
    reg = (admin1 or "").strip().lower()

    if codigo == "US":
        if "alaska" in reg or lat >= 51.0 and lon <= -130.0:
            return "Alaska"
        if "hawaii" in reg or (18.5 <= lat <= 23.0 and -161.0 <= lon <= -154.0):
            return "Hawaii"
        return "United States of America"

    if codigo == "PT":
        if "azores" in reg or "acores" in reg or "açores" in reg or lon <= -24.0:
            return "Azores"
        if "madeira" in reg or (32.0 <= lat <= 33.5 and -17.5 <= lon <= -16.0):
            return "Madeira"
        return "Portugal"

    if codigo == "NO" and lat >= 74.0:
        return "Svalbard"

    return ISO2_PARA_PAIS.get(codigo)


def slug_pais(nome: str) -> str:
    """Converte o nome de um país para um identificador ASCII seguro para arquivos.

    Args:
        nome: Nome oficial ou livre do país ou território.

    Returns:
        String em minúsculas contendo apenas letras ASCII, números e sublinhados.
    """
    sem_acento = unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", sem_acento.lower()).strip("_")


def normalizar_nome_pais(nome: str) -> str:
    """Unifica nomes e aliases em português para o nome oficial no GeoGuessr.

    Args:
        nome: Nome do país informado pelo usuário, scraper ou banco de dados.

    Returns:
        Nome oficial presente em `PAISES_GEOGUESSR` quando reconhecido, `'Desconhecido'`
        para entrada vazia, ou o texto limpo original caso não haja correspondência.
    """
    if not nome:
        return "Desconhecido"
    chave = nome.strip().lower()
    if chave in ALIASES_PAIS:
        return ALIASES_PAIS[chave]
    for oficial in PAISES_GEOGUESSR:
        if oficial.lower() == chave:
            return oficial
    return nome.strip()
