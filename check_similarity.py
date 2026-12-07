import argparse
import duckdb
from plip.plip import PLIP
import numpy as np
from preprocess_data import safe_execute

plip = PLIP('vinid/plip')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['all', 'text', 'image'], default='all')
    parser.add_argument("--db", required=False, default='test.db')

    parsed = parser.parse_args()
    conn = duckdb.connect(parsed.db)
    cursor = conn.cursor()
    plip = PLIP('vinid/plip')

    embed_table = f'rag_embed_{parsed.mode}'
    safe_execute(cursor, f"create or replace table {embed_table} (dr int, embed float[512])")

    suffix = '' if parsed.mode == 'all' else parsed.mode
    table_to_use = f'rag_summary_{suffix}'
    safe_execute(cursor, f"select dr, summary from {table_to_use}")
    summaries = list(cursor.fetchall())
    all_summaries = list([t[1] for t in summaries])
    text_embeddings = plip.encode_text(all_summaries, batch_size=32)
    text_embeddings = text_embeddings/np.linalg.norm(text_embeddings, ord=2, axis=-1, keepdims=True)
    for dr_idx, (dr, _) in enumerate(summaries):
        print("DR idx: ", dr_idx, len(summaries))
        cursor.execute(f"insert into {embed_table} values (?, ?)", (dr, text_embeddings[dr_idx]))
    cursor.close()
    conn.close()


if __name__ == '__main__':
    main()