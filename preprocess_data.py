import argparse
import math
from pathlib import Path

import duckdb
import json
import os

from file_utils import json_read_file, just_read, just_write, traceprov_assert_safe_run
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from datasets import Dataset, Image


from plip.plip import PLIP
import numpy as np

plip = PLIP('vinid/plip')

load_dotenv()

RAW_DATA = 'raw_data'
ORDER_DATA = 'order_data'
QA_SPLIT_DATA ='qa_split'
QA_SUMMARY_DATA ='qa_summary'
IMAGE_SPLIT_DATA = 'image_split'
EMBED_TABLE = "summary_embed"
IMG_EMBED_TABLE = "img_embed"


def preprocess_data(target_file, files, data_dir: Path):
    target_db = f"{target_file}.db"
    traceprov_assert_safe_run(f"rm -f {target_db}")
    conn = duckdb.connect(target_db)
    cursor = conn.cursor()
    cursor.execute("load parquet;")
    for file_idx, file in enumerate(files):
        current_db = f'db_{file_idx}'
        current_file = f"{file}"
        complete_path = data_dir / current_file
        cursor.execute(f"attach '{complete_path.as_posix()}' as {current_db}")
        qual_name = f"{current_db}.file"
        if file_idx == 0:
            cursor.execute(f"create table {RAW_DATA} as (select * from {qual_name} where 1=0)")
        cursor.execute(f"insert into {RAW_DATA} select * from {qual_name}")
        print("on file: ", file)
    cursor.close()
    conn.close()

def safe_execute(cursor, sql, values=None):
    print("Executing: ", sql, values)
    if values is None:
        cursor.execute(sql)
    else:
        cursor.execute(sql, values)

def _concat(qa_pairs):
    qa_concat = []
    for qa_pair in qa_pairs:
        question = qa_pair['question']
        answer = qa_pair['answer']
        qa_concat = [*qa_concat, f"QUESTION: {question}\nANSWER: {answer}"]
    return '\n\n'.join(qa_concat)

def fetch_image(cursor, dr, table_name='image_split'):
    safe_execute(cursor, f"select image['bytes'] from {table_name} as image_split(image, dr) where dr={dr}")
    image_bytes = cursor.fetchall()
    assert len(image_bytes) == 1
    image = Image().decode_example(dict(bytes=image_bytes[0][0], path=None))
    return image

def generate_summary(cursor, prefix):
    summary_results = dict()
    safe_execute(cursor, f"select dr, list({QA_SPLIT_DATA}) from {QA_SPLIT_DATA} group by dr;")
    results = cursor.fetchall()
    llm = ChatOpenAI(
        model="deepseek-flash",  # This targets DeepSeek-V3. Use "deepseek-reasoner" for DeepSeek-R1.
        openai_api_key=os.environ["DEEPSEEK_API_KEY"],
        openai_api_base="https://api.deepseek.com",
        temperature=0.0,
        extra_body={"thinking": {"type": "disabled"}}
    )

    INITIAL_MESSAGE = [
        "You are a simple summarizer. You are passed a list of question and answer pairs"
        "which you should summarize into one sentence, removing any redundancy between the questions and their answers. DO NOT USE"
        "RELY ON PAST KNOWLEDGE. USE INFORMATION THAT IS PRESENT IN THE QUESTION AND ANSWER PAIRS"
        "YOU MIGHT BE GIVEN MULTIPLE SUCH QUESTION AND ANSWER PAIRS AND YOU HAVE TO ALSO REMOVE REDUNDANT INFORMATION ACROSS QUESTIONS TOO."
        "LIMIT YOUR OUTPUT TO 75 TOKENS. DO NOT ADD PHRASES LIKE \"IMAGE SHOWS\" OR ANY SUCH VARIATION"
    ]
    safe_execute(cursor, f"select count(*) from {QA_SUMMARY_DATA}")
    version = list(cursor.fetchall())[0][0]
    plip = PLIP('vinid/plip')
    imp_results = list(results)
    
    for row_idx, (dr, qa_pairs) in enumerate(imp_results):
        qa_concat = _concat(qa_pairs)
        print(f"ON {row_idx+1}/{len(imp_results)}", qa_concat, sep='\n')
        messages = [('system', INITIAL_MESSAGE[0]),  ('human', qa_concat)]
        response = llm.invoke(messages)
        summary = response.content
        # if len(summary) > 75:
        #     raise Exception(f"Got summary > 75: \n {summary}")
        print("summarized: ", summary)
        text_embeddings = plip.encode_text([summary], batch_size=1)
        # image_embeddings = plip.encode_images([fetch_image(cursor, dr)], batch_size=1)
        print(text_embeddings)
        safe_execute(cursor, f"insert into {QA_SUMMARY_DATA} VALUES ({dr},  {version}, ?)", (summary,))
        # print(image_embeddings)
        summary_results[dr] = summary
    just_write(f"./{prefix}_summary.json", json.dumps(summary_results, indent=4))

def split_data(target_file, parsed):
    target_db = f"{target_file}.db"
    conn = duckdb.connect(target_db)
    cursor = conn.cursor()
    safe_execute(cursor, "SET memory_limit='12GB'")
    # Check if sha256 is stable or not (it simplifies SO MANY THINGS)
    if parsed.check_distinct:
        print("checking distinct!")
        distinct_check_sql = just_read("distinct_check.sql")
        safe_execute(cursor, distinct_check_sql)
        rows = cursor.fetchall()
        assert len(rows) == 0
    if parsed.create_order:
        print("creating order data")
        cursor.execute(f"create or replace table {ORDER_DATA} as (select *, dense_rank() over (order by sha256(image['bytes'])) as dr from raw_data)")
    if parsed.split_table:
        print("splitting table")
        cursor.execute(f"create or replace table {QA_SPLIT_DATA} as (select distinct question, answer, dr from {ORDER_DATA} )")
        cursor.execute(f"create or replace table {IMAGE_SPLIT_DATA} as (select ANY_VALUE(image), dr from {ORDER_DATA} group by dr )")

    cursor.close()
    conn.close()
    print("Split data correct!")


def summarize_data(target_file, parsed):
    if not parsed.llm_summary: return
    if target_file != 'train': return
    target_db = f"{target_file}.db"
    conn = duckdb.connect(target_db)
    cursor = conn.cursor()
    safe_execute(cursor, "SET memory_limit='12GB'")
    llm_summary_col = "llm_summary"
    print("summarizing via llm")
    cursor.execute(f"alter table {QA_SPLIT_DATA} drop column if exists {llm_summary_col};")
    cursor.execute(f"create or replace table {QA_SUMMARY_DATA} (dr int,  version int, {llm_summary_col} varchar)")
    generate_summary(cursor, target_file)

    cursor.close()
    conn.close()
    print("summary data correct!")

def add_embed(target_file, parsed):
    if not parsed.add_embed: return
    target_db = f"{target_file}.db"
    conn = duckdb.connect(target_db)
    cursor = conn.cursor()
    plip = PLIP('vinid/plip')
    # text_embeddings = plip.encode_text([summary], batch_size=1)
    # text_embeddings = text_embeddings/np.linalg.norm(text_embeddings, ord=2, axis=-1, keepdims=True)

    # print(text_embeddings)
    # print(text_embeddings.shape)
    # print(text_embeddings.dtype)
    safe_execute(cursor, "select dr, llm_summary from qa_summary;")
    summaries = list(cursor.fetchall())

    safe_execute(cursor, f"create or replace table {EMBED_TABLE} (dr int, embed float[512])")
    # summaries = summaries[:4]
    all_summaries = list([t[1] for t in summaries])
    text_embeddings = plip.encode_text(all_summaries, batch_size=32)
    text_embeddings = text_embeddings/np.linalg.norm(text_embeddings, ord=2, axis=-1, keepdims=True)
    for dr_idx, (dr, _) in enumerate(summaries):
        print("DR idx: ", dr_idx, len(summaries))
        # temp_table = dict(dr=0, embed=text_embeddings)
        # cursor.execute(f"create or replace table temp_{EMBED_TABLE} as (select * from text_embeddings)")
        # safe_execute(cursor, f"create table temp_{EMBED_TABLE} as (select * from temp_table)")
        cursor.execute(f"insert into {EMBED_TABLE} values (?, ?)", (dr, text_embeddings[dr_idx]))
    cursor.close()
    conn.close()

def add_image_embed(target_file, parsed):
    if not parsed.add_image_embed: return
    target_db = f"{target_file}.db"
    conn = duckdb.connect(target_db)
    cursor = conn.cursor()
    plip = PLIP("vinid/plip")
    safe_execute(cursor, "select distinct dr from image_split as image_split(image, dr)")

    possible_dr = list([t[0] for t in list(cursor.fetchall())])

    safe_execute(cursor, f"create or replace table {IMG_EMBED_TABLE} (dr int, embed float[512])")
    chunk_size = 4
    total_dirs = 0
    chunked = []
    for chunk_idx in range(math.ceil(len(possible_dr) / chunk_size)):
        start = chunk_idx*chunk_size
        current_drs = possible_dr[start:start+chunk_size]
        assert len(current_drs) > 0
        total_dirs += len(current_drs)
        chunked.append(list(current_drs))
    assert len(possible_dr) == total_dirs, f"Got the total dirs to be different! {len(possible_dr)}, {total_dirs}"
    for chunk_idx, current_dir in enumerate(chunked):
        print("on: ", chunk_idx, len(chunked))
        images = list([fetch_image(cursor, p_dr) for p_dr in current_dir])
        image_embeddings = plip.encode_images(images, batch_size=chunk_size)
        image_embeddings = image_embeddings / np.linalg.norm(image_embeddings, ord=2, axis=-1, keepdims=True)
        print("Image embeddings shape: ", image_embeddings.shape)
        for (dr_idx, dr) in enumerate(current_dir):
            print("DR Idx: ", dr_idx, len(images))
            cursor.execute(f"insert into {IMG_EMBED_TABLE} values (?, ?)", (dr, image_embeddings[dr_idx]))
    # print("DRS: ", possible_dr)
    cursor.close()
    conn.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default='data/')
    parser.add_argument("--create_data", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--check_distinct", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--create_order", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--split_table", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--llm_summary", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--add_embed", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--add_image_embed", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--mode", choices=['all', 'train', 'test'], required=False, default='all')
    parsed = parser.parse_args()
    if parsed.mode == 'all':
        choices = ['train', 'test']
    else:
        choices = [parsed.mode]
    data_dir = Path(parsed.data_dir)
    datasets = json_read_file("dataset.json")
    for key, files in datasets.items():
        if not key in choices:
            print("Skipping over ", key)
            continue
        if parsed.create_data:
            preprocess_data(key, files, data_dir)
        split_data(key, parsed)
        summarize_data(key, parsed)
        add_embed(key, parsed)
        add_image_embed(key, parsed)
if __name__ == '__main__':
    main()
