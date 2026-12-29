from selective_kv_reload.innovations import score_block_salience, select_salience_blocks


def test_salience_prefers_rare_code_blocks_over_filler():
    blocks = [
        "The river flows through the quiet valley near the old mill every summer morning.",
        "The access code for the silent lagoon vault is 560210. Do not share this code.",
        "History of the region began centuries ago when farmers settled along the ridge.",
        "Operation Silver Crest release version 5.4.11 confirmed final by board review.",
    ]
    scores = score_block_salience(blocks)
    assert scores[1] > scores[0]
    assert scores[3] > scores[2]

    picked = select_salience_blocks(blocks, share=0.5)
    assert picked == [1, 3]
