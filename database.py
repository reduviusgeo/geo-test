import sqlite3

DB_PATH = "metas.db"


def inicializar_banco(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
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

    # Migração segura para bancos já existentes
    colunas = {row[1] for row in cursor.execute("PRAGMA table_info(metas)").fetchall()}
    if "titulo" not in colunas:
        cursor.execute("ALTER TABLE metas ADD COLUMN titulo TEXT")
    if "origem" not in colunas:
        cursor.execute("ALTER TABLE metas ADD COLUMN origem TEXT DEFAULT 'plonkit'")

    conn.commit()
    conn.close()


def salvar_meta(
    pais,
    regiao,
    categoria,
    descricao,
    imagem_url,
    imagem_local,
    fonte_url,
    titulo=None,
    origem="plonkit",
    db_path: str = DB_PATH,
) -> int:
    inicializar_banco(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO metas (pais, regiao, categoria, descricao, imagem_url, imagem_local, fonte_url, titulo, origem)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (pais, regiao, categoria, descricao, imagem_url, imagem_local, fonte_url, titulo, origem))

    novo_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return int(novo_id)


def carregar_todas_metas(db_path: str = DB_PATH) -> dict[int, dict]:
    inicializar_banco(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, pais, regiao, categoria, descricao, imagem_local, fonte_url, titulo, origem
        FROM metas
    """)
    resultado = {}
    for row in cursor.fetchall():
        resultado[int(row[0])] = {
            "id": int(row[0]),
            "pais": row[1],
            "regiao": row[2],
            "categoria": row[3] or "Geral",
            "descricao": row[4],
            "imagem_local": row[5],
            "fonte_url": row[6],
            "titulo": row[7],
            "origem": row[8] or "plonkit",
        }
    conn.close()
    return resultado


if __name__ == "__main__":
    inicializar_banco()
    print("Banco de dados verificado/atualizado com sucesso.")
