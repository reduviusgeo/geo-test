from dataclasses import dataclass, field


@dataclass(frozen=True)
class PrevisaoPais:
    """Representa uma previsão de país retornada pelo geolocalizador.

    Attributes:
        pais: Nome oficial do país ou território no GeoGuessr.
        confianca_pct: Probabilidade calibrada entre 0.1 e 99.9.
    """

    pais: str
    confianca_pct: float


@dataclass(frozen=True)
class PrevisaoSubdivisao:
    """Representa uma previsão de subdivisão (estado, província, oblast, kraj, etc.).

    Attributes:
        subdivisao: Nome da subdivisão administrativa de 1º nível.
        pais: Nome oficial do país a que pertence a subdivisão.
        confianca_pct: Probabilidade relativa dentro do país previsto (0.1 a 99.9).
    """

    subdivisao: str
    pais: str
    confianca_pct: float


@dataclass
class Meta:
    """Representa uma pista visual (meta) cadastrada no banco local.

    Attributes:
        id: Identificador único no banco SQLite.
        pais: Nome do país ou território associado à pista.
        regiao: Sub-região opcional dentro do país.
        categoria: Categoria da pista (ex.: postes, placas, solo).
        descricao: Texto descritivo da pista visual.
        imagem_local: Caminho relativo para a imagem de referência, se existir.
        fonte_url: URL de origem ou marcador 'manual'.
        titulo: Título curto opcional para metas manuais.
        origem: Origem do registro ('plonkit' ou 'manual').
    """

    id: int
    pais: str
    regiao: str | None
    categoria: str
    descricao: str
    imagem_local: str | None
    fonte_url: str | None
    titulo: str | None = None
    origem: str = "plonkit"


@dataclass
class MetaRanqueada:
    """Meta candidata enriquecida com pontuação de similaridade e verificação VLM.

    Attributes:
        id: Identificador único no banco SQLite.
        pais: Nome original do país no banco.
        pais_normalizado: Nome oficial normalizado na lista do GeoGuessr.
        regiao: Sub-região opcional dentro do país.
        categoria: Categoria da pista.
        descricao: Texto descritivo da pista.
        imagem_local: Caminho da imagem de referência local.
        fonte_url: URL de origem ou marcador 'manual'.
        titulo: Título curto opcional.
        origem: Origem do registro.
        rank: Posição no ranking SigLIP antes do filtro VLM.
        score: Pontuação combinada z-score + bônus de país.
        relevancia_pct: Relevância normalizada entre 0.1 e 99.9.
        vlm_confirmado: Veredicto visual do VLM, ou None se não executado.
        vlm_confianca: Confiança (0 a 99.9) informada pelo VLM.
        vlm_motivo: Justificativa textual retornada pelo VLM.
    """

    id: int
    pais: str
    pais_normalizado: str
    regiao: str | None
    categoria: str
    descricao: str
    imagem_local: str | None
    fonte_url: str | None
    titulo: str | None
    origem: str
    rank: int
    score: float
    relevancia_pct: float
    vlm_confirmado: bool | None = None
    vlm_confianca: float | None = None
    vlm_motivo: str = ""


@dataclass
class ResultadoAnalise:
    """Resultado consolidado da análise híbrida de uma imagem de Street View.

    Attributes:
        paises: Lista ordenada dos países mais prováveis segundo o StreetCLIP.
        paises_alvo_metas: Subconjunto de países usados para filtrar metas no SigLIP.
        metas: Metas finais confirmadas ou ranqueadas pelo SigLIP.
        metas_descartadas: Metas rejeitadas na etapa de verificação VLM.
        vlm_filtrou: Indica se o VLM filtrou as candidatas com resposta estruturada.
        sem_metas_no_banco: Indica ausência de metas locais para os países previstos.
        analise_vlm: Resumo textual ou aviso operacional da etapa VLM.
        modelo_vlm: Nome do modelo Ollama utilizado, quando aplicável.
        tempo_s: Duração total da análise em segundos.
    """

    paises: list[PrevisaoPais] = field(default_factory=list)
    subdivisoes: list[PrevisaoSubdivisao] = field(default_factory=list)
    paises_alvo_metas: list[str] = field(default_factory=list)
    metas: list[MetaRanqueada] = field(default_factory=list)
    metas_descartadas: list[MetaRanqueada] = field(default_factory=list)
    vlm_filtrou: bool = False
    sem_metas_no_banco: bool = False
    analise_vlm: str = ""
    modelo_vlm: str | None = None
    tempo_s: float = 0.0
