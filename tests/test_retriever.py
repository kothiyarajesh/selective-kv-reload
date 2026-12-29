from selective_kv_reload.retriever import BlockLexicalIndex, extract_code_prefixes


def test_extract_code_prefixes_rescues_near_miss():
    prefixes = extract_code_prefixes("560216")
    assert "5602" in prefixes
    assert "56021" in prefixes


def test_block_retriever_two_hop_with_draft():
    blocks = [
        "Filler text about history and geography.",
        "Elena Vance works at Quorix Aerospace as a lead engineer.",
        "Filler text about rivers and bridges.",
        "The headquarters of Quorix Aerospace is located in Turin.",
    ]
    idx = BlockLexicalIndex(blocks)
    q = "What is the headquarters city of the company Elena Vance works for?"
    top_q = idx.top_k(q, k=1, expand_neighbors=0)
    assert top_q == [1]

    top_draft = idx.top_k(q, k=2, draft_answer="Quorix Aerospace, Helsinki", expand_neighbors=0)
    assert 1 in top_draft and 3 in top_draft


def test_block_retriever_near_miss_prefix_match():
    blocks = [
        "The access code for the coral harbor vault is 119204.",
        "The access code for the silent lagoon vault is 560210.",
        "Random filler paragraph without codes.",
    ]
    idx = BlockLexicalIndex(blocks)
    scores = idx.score_blocks("Give the code", draft_answer="560216", expand_neighbors=0)
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]
