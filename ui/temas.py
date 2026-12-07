TEMAS: dict[str, dict[str, str]] = {
    "escuro": {
        "bg": "#181a1d",
        "sidebar": "#202327",
        "surface": "#252930",
        "surface_hover": "#2f343d",
        "active_pill": "#353c48",
        "border": "#343a44",
        "text": "#ffffff",
        "text_muted": "#b4bbc6",
        "accent": "#3b82f6",
    },
    "claro": {
        "bg": "#ffffff",
        "sidebar": "#f2f4f7",
        "surface": "#e8ecf2",
        "surface_hover": "#dde3ec",
        "active_pill": "#d5dfee",
        "border": "#cbd2dc",
        "text": "#000000",
        "text_muted": "#4a515c",
        "accent": "#2563eb",
    },
}


def obter_paleta(tema_escuro: bool) -> dict[str, str]:
    """Retorna o dicionário de cores correspondente ao tema selecionado.

    Args:
        tema_escuro: True para tema escuro, False para tema claro.

    Returns:
        Dicionário mapeando tokens de cor para valores hexadecimais.
    """
    return TEMAS["escuro" if tema_escuro else "claro"]


def estilo_janela_principal(p: dict[str, str]) -> str:
    """Gera o stylesheet global da janela principal e das barras de rolagem.

    Args:
        p: Paleta de cores do tema ativo.

    Returns:
        String QSS pronta para aplicar em `QMainWindow`.
    """
    return f"""
        QMainWindow, QWidget {{
            background-color: {p['bg']};
            color: {p['text']};
            font-family: "Segoe UI", sans-serif;
        }}
        QScrollArea {{
            background: transparent;
            border: none;
        }}
        QScrollBar:vertical, QScrollBar:horizontal {{
            background: {p['bg']};
            width: 10px;
            height: 10px;
            margin: 0px;
        }}
        QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
            background: {p['border']};
            border-radius: 5px;
            min-width: 24px;
            min-height: 24px;
        }}
        QScrollBar::add-line, QScrollBar::sub-line {{
            width: 0px;
            height: 0px;
        }}
        QScrollBar::add-page, QScrollBar::sub-page {{
            background: transparent;
        }}
    """


def estilo_botao_secundario(p: dict[str, str]) -> str:
    """Gera o stylesheet para botões secundários da área principal.

    Args:
        p: Paleta de cores do tema ativo.

    Returns:
        String QSS para botões secundários.
    """
    return (
        f"QPushButton {{ background-color: {p['surface']}; color: {p['text']}; "
        f"border: 1px solid {p['border']}; border-radius: 8px; padding: 0 14px; font-weight: 600; }}"
        f"QPushButton:hover {{ background-color: {p['surface_hover']}; }}"
        f"QPushButton:disabled {{ color: {p['text_muted']}; }}"
    )


def estilo_botao_primario(p: dict[str, str]) -> str:
    """Gera o stylesheet para o botão de ação principal.

    Args:
        p: Paleta de cores do tema ativo.

    Returns:
        String QSS para o botão primário.
    """
    return (
        f"QPushButton {{ background-color: {p['accent']}; color: #ffffff; "
        f"border: none; border-radius: 8px; padding: 0 16px; font-weight: 700; }}"
        f"QPushButton:hover {{ background-color: #2563eb; }}"
        f"QPushButton:disabled {{ background-color: {p['surface']}; color: {p['text_muted']}; "
        f"border: 1px solid {p['border']}; }}"
    )


def estilo_seta_carrossel(p: dict[str, str]) -> str:
    """Gera o stylesheet para os botões de navegação lateral do carrossel.

    Args:
        p: Paleta de cores do tema ativo.

    Returns:
        String QSS para botões de rolagem horizontal.
    """
    return (
        f"QPushButton {{ background-color: {p['surface']}; color: {p['text']}; "
        f"border: 1px solid {p['border']}; border-radius: 8px; font-size: 22px; font-weight: 700; }}"
        f"QPushButton:hover {{ background-color: {p['surface_hover']}; }}"
    )


def estilo_botao_sidebar(p: dict[str, str], ativo: bool) -> str:
    """Gera o stylesheet de um item da barra lateral esquerda.

    Args:
        p: Paleta de cores do tema ativo.
        ativo: Indica se o item representa a tela atualmente selecionada.

    Returns:
        String QSS para o botão da sidebar.
    """
    bg = p["active_pill"] if ativo else "transparent"
    peso = "700" if ativo else "500"
    return (
        f"QPushButton {{ background-color: {bg}; color: {p['text']}; border: none; "
        f"border-radius: 10px; text-align: left; padding-left: 14px; font-size: 13px; font-weight: {peso}; }}"
        f"QPushButton:hover {{ background-color: {p['surface_hover']}; }}"
    )
