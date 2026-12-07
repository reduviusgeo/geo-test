import sqlite3
from contextlib import closing

from modelos import Meta

DB_PATH = "metas.db"


def inicializar_banco(db_path: str = DB_PATH) -> None:
    """Cria a tabela `metas` e aplica migrações de colunas ausentes em bancos antigos.

    Args:
        db_path: Caminho do arquivo SQLite a inicializar.
    """
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS metas (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pais TEXT NOT NULL,
                    regiao TEXT,
                    categoria TEXT,
                    descricao TEXT NOT NULL,
                    imagem_url TEXT,
                    imagem_local TEXT,
                    fonte_url TEXT,
                    titulo TEXT,
                    origem TEXT DEFAULT 'plonkit'
                )
            """)
            colunas = {row[1] for row in cursor.execute("PRAGMA table_info(metas)").fetchall()}
            if "titulo" not in colunas:
                cursor.execute("ALTER TABLE metas ADD COLUMN titulo TEXT")
            if "origem" not in colunas:
                cursor.execute("ALTER TABLE metas ADD COLUMN origem TEXT DEFAULT 'plonkit'")


def salvar_meta(
    pais: str,
    regiao: str | None,
    categoria: str,
    descricao: str,
    imagem_url: str | None,
    imagem_local: str | None,
    fonte_url: str | None,
    titulo: str | None = None,
    origem: str = "plonkit",
    db_path: str = DB_PATH,
) -> int:
    """Persiste uma nova meta no banco SQLite garantindo o esquema atualizado.

    Args:
        pais: Nome do país associado à pista.
        regiao: Sub-região opcional dentro do país.
        categoria: Categoria da pista visual.
        descricao: Texto descritivo da meta.
        imagem_url: URL original da imagem, quando raspada.
        imagem_local: Caminho local da imagem salva em disco.
        fonte_url: URL de referência ou `'manual'`.
        titulo: Título opcional para identificar a meta.
        origem: Origem do registro (`'plonkit'` ou `'manual'`).
        db_path: Caminho do arquivo SQLite de destino.

    Returns:
        Identificador inteiro recém-gerado para o registro inserido.
    """
    inicializar_banco(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO metas (
                    pais, regiao, categoria, descricao,
                    imagem_url, imagem_local, fonte_url, titulo, origem
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pais, regiao, categoria, descricao, imagem_url, imagem_local, fonte_url, titulo, origem),
            )
            return int(cursor.lastrowid)


def meta_existe(pais: str, descricao: str, db_path: str = DB_PATH) -> bool:
    """Verifica se já existe uma meta idêntica cadastrada para o país informado.

    Args:
        pais: Nome do país associado à pista.
        descricao: Texto descritivo completo da pista.
        db_path: Caminho do arquivo SQLite consultado.

    Returns:
        True se já houver registro com o mesmo país e descrição.
    """
    inicializar_banco(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT 1 FROM metas WHERE lower(pais) = lower(?) AND descricao = ? LIMIT 1",
            (pais, descricao),
        )
        return cursor.fetchone() is not None


def carregar_todas_metas(db_path: str = DB_PATH) -> dict[int, Meta]:
    """Carrega todas as metas cadastradas indexadas pelo seu ID no banco.

    Args:
        db_path: Caminho do arquivo SQLite de origem.

    Returns:
        Dicionário mapeando `id` para instâncias de `Meta`.
    """
    inicializar_banco(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, pais, regiao, categoria, descricao, imagem_local, fonte_url, titulo, origem
            FROM metas
            ORDER BY id
            """
        )
        resultado: dict[int, Meta] = {}
        for row in cursor.fetchall():
            meta_id = int(row[0])
            resultado[meta_id] = Meta(
                id=meta_id,
                pais=row[1],
                regiao=row[2],
                categoria=row[3] or "Geral",
                descricao=row[4],
                imagem_local=row[5],
                fonte_url=row[6],
                titulo=row[7],
                origem=row[8] or "plonkit",
            )
        return resultado


if __name__ == "__main__":
    inicializar_banco()
    print("Banco de dados verificado/atualizado com sucesso.")
