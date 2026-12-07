import argparse

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import duckdb
from preprocess_data import _concat as concat_qa_pairs
import os

def generate_summary(retrieved, max_limit=75):
    llm = ChatOpenAI(
        model="deepseek-flash",
        openai_api_key=os.environ["DEEPSEEK_API_KEY"],
        openai_api_base="https://api.deepseek.com",
        temperature=0.0,
        extra_body={"thinking": {"type": "disabled"}}
    )
    if max_limit:
        max_limit_clause = f"LIMIT YOUR OUTPUT TO {max_limit} TOKENS"
    else:
        max_limit_clause = ''
    INITIAL_MESSAGE = [
        "You are a simple summarizer. You are passed a list of question and answer pairs"
        "which you should summarize into one sentence, removing any redundancy between the questions and their answers. DO NOT USE"
        "RELY ON PAST KNOWLEDGE. USE INFORMATION THAT IS PRESENT IN THE QUESTION AND ANSWER PAIRS"
        "YOU MIGHT BE GIVEN MULTIPLE SUCH QUESTION AND ANSWER PAIRS AND YOU HAVE TO ALSO REMOVE REDUNDANT INFORMATION ACROSS QUESTIONS TOO."
        f"{max_limit_clause}. DO NOT ADD PHRASES LIKE \"IMAGE SHOWS\" OR ANY SUCH VARIATION"
    ]
    messages = [('system', INITIAL_MESSAGE[0]),  ('human', retrieved)]
    response = llm.invoke(messages)
    summary = response.content
    return summary

def handle_dr(cursor, dr, mode='all', table_to_use=None):
    cursor.execute(f"select list(qa_split) from test.qa_split where dr={dr}")
    qa_pairs = cursor.fetchall()
    # print(qa_pairs[0][0])
    current_qa_pairs_concat = concat_qa_pairs(qa_pairs[0][0])

    # First, fetch all the txts that are close to the current vector.
    vector_clause = f"(select embed from test.img_embed where dr={dr})"
    text_clause = f"select dr from train.summary_embed order by array_cosine_distance(embed, {vector_clause}) limit 5"
    cursor.execute(f"select llm_summary from train.qa_summary where dr in ({text_clause})")
    direct_text_clauses = cursor.fetchall()

    img_clause = f"select dr from train.img_embed order by array_cosine_distance(embed, {vector_clause}) limit 5"
    cursor.execute(f"select llm_summary from train.qa_summary where dr in ({img_clause})")
    direct_img_clauses = cursor.fetchall()

    if mode == 'all':
        clauses = [*direct_text_clauses, *direct_img_clauses]
    elif mode == 'image':
        clauses = [*direct_img_clauses]
    elif mode == 'text':
        clauses = [*direct_text_clauses]
    else:
        raise Exception("got mode: ", mode)
    all_possible_summaries = list(t[0] for t in [*clauses])
    all_possible_summaries_joined = '\n'.join(set(all_possible_summaries))

    rag_summarized = generate_summary(all_possible_summaries_joined)
    print("Original: ", all_possible_summaries_joined)
    print('Summary: ', rag_summarized)
    if table_to_use is not None:
        cursor.execute(f"insert into test.{table_to_use} values (?, ?)", [dr, rag_summarized])


def setup_conn():
    conn = duckdb.connect()
    cursor = conn.cursor()
    cursor.execute("attach 'train.db' as train")
    cursor.execute("attach 'test.db' as test")
    return conn, cursor

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=['all', 'image', 'text'], required=True)
    parsed = parser.parse_args()
    conn, cursor = setup_conn()
    suffix = '' if parsed.mode == 'all' else parsed.mode
    table_to_use = f'rag_summary_{suffix}'
    cursor.execute(f"drop table if exists test.{table_to_use}")
    cursor.execute(f"create table if not exists test.{table_to_use} (dr int, summary text)");
    cursor.execute("select distinct dr  from test.qa_summary;")
    dr_list = list([f[0] for f in cursor.fetchall()])

    for dr_idx, dr in enumerate(dr_list):
        print("DR: ", dr_idx, len(dr_list))
        handle_dr(cursor, dr, parsed.mode, table_to_use)

    cursor.close()
    conn.close()


if __name__ == '__main__':
    main()