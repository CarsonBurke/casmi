import numpy as np
import torch

from casmi.aligned.head import PairTable, TokenHead, list_loss


def table():
    # spellings: BOS 5 6 EOS | BOS 7 EOS | BOS 5 7 7 EOS  (BOS 1, EOS 2)
    sp_tok = np.array([1, 5, 6, 2, 1, 7, 2, 1, 5, 7, 7, 2], np.uint8)
    sp_off = np.array([0, 4, 7, 12])
    spelling = np.array([2, 0, 1])
    off = np.array([0, 4, 7, 9])
    tok = np.arange(18, dtype=np.float16).reshape(9, 2)
    return PairTable.of(tok, off, sp_tok, sp_off, spelling), tok


def test_pair_targets_are_each_spellings_tokens_after_its_start():
    t, tok = table()
    assert t.tokens.tolist() == [5, 7, 7, 2, 5, 6, 2, 7, 2]
    ids, terms, seg, pos = t.gather(torch.tensor([2, 0]))
    assert ids.tolist() == [7, 2, 5, 7, 7, 2]
    assert seg.tolist() == [0, 0, 1, 1, 1, 1] and pos.tolist() == [0, 1, 0, 1, 2, 3]
    torch.testing.assert_close(terms, torch.from_numpy(tok[[7, 8, 0, 1, 2, 3]].astype(np.float32)))


def test_the_untrained_head_is_the_writers_read():
    t, tok = table()
    head = TokenHead(vocab=8)
    pairs = torch.tensor([0, 1, 2])
    s = head(*t.gather(pairs), pairs=3)
    want = -np.add.reduceat(tok[:, 0].astype(np.float64), [0, 4, 7])
    torch.testing.assert_close(s.double(), torch.from_numpy(want))


def test_context_does_not_cross_pairs():
    t, _ = table()
    head = TokenHead(vocab=8)
    nn_ = head.mlp[-1]
    torch.nn.init.normal_(nn_.weight)
    one = head(*t.gather(torch.tensor([1])), pairs=1)
    both = head(*t.gather(torch.tensor([0, 1])), pairs=2)
    torch.testing.assert_close(both[1], one[0])


def test_list_loss_is_the_mean_cross_entropy_of_groups_with_a_target():
    s = torch.tensor([1.0, 2.0, 0.5, 3.0, -1.0, 0.0])
    group = torch.tensor([0, 0, 0, 1, 1, 2])
    target = torch.tensor([False, True, False, False, True, False])
    got = list_loss(s, group, target, 3)
    want = (torch.nn.functional.cross_entropy(s[:3][None], torch.tensor([1]))
            + torch.nn.functional.cross_entropy(s[3:5][None], torch.tensor([1]))) / 2
    torch.testing.assert_close(got, want)


def test_the_untrained_judge_is_the_token_head_and_lists_do_not_mix():
    from casmi.aligned.head import Judge

    t, tok = table()
    judge = Judge(vocab=8)
    pairs = torch.tensor([0, 1, 2])
    group = torch.tensor([0, 0, 1])
    s = judge(*t.gather(pairs), pairs=3, group=group)
    torch.testing.assert_close(s, judge.head(*t.gather(pairs), pairs=3))
    torch.nn.init.normal_(judge.out.weight)
    alone = judge(*t.gather(torch.tensor([2])), pairs=1, group=torch.tensor([0]))
    both = judge(*t.gather(pairs), pairs=3, group=group)
    sized = judge(*t.gather(pairs, targets=len(tok)), pairs=3, group=group, list_shape=(2, 2))
    torch.testing.assert_close(sized, both)
    torch.testing.assert_close(both[2], alone[0])  # list 1 does not see list 0
    swapped = judge(*t.gather(torch.tensor([1, 0, 2])), pairs=3, group=group)
    torch.testing.assert_close(swapped[[1, 0, 2]], both)  # a list is a set


def test_a_table_channel_reads_its_pairs_features_with_a_present_flag():
    import polars as pl

    from casmi.aligned.head import Judge, TableChannel

    keys = pl.DataFrame({"qid": [0, 0, 1], "drawing_id": [5, 6, 7]})
    ch = TableChannel.of_frame(pl.DataFrame({"qid": [0, 1], "drawing_id": [6, 7], "a": [1.5, 2.5]}), keys)
    assert ch.width == 2
    assert ch(torch.tensor([2, 0, 1]), None).tolist() == [[2.5, 1.0], [0.0, 0.0], [1.5, 1.0]]
    t, _ = table()
    judge = Judge(vocab=8, channels=[ch])
    pairs = torch.tensor([0, 1, 2])
    s = judge(*t.gather(pairs), pairs=3, group=torch.tensor([0, 0, 1]), ids=pairs)
    torch.testing.assert_close(s, judge.head(*t.gather(pairs), pairs=3))


def test_a_writer_free_judge_reads_no_c2_term():
    from casmi.aligned.head import Judge

    t, _ = table()
    judge = Judge(vocab=8, writer_free=True)
    for m in judge.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight)
    pairs = torch.tensor([0, 1, 2])
    tokens, terms, seg, pos = t.gather(pairs)
    group = torch.tensor([0, 0, 1])
    a = judge(tokens, terms, seg, pos, pairs=3, group=group)
    b = judge(tokens, terms * 7 + 3, seg, pos, pairs=3, group=group)
    torch.testing.assert_close(a, b)
    assert not torch.allclose(a, Judge(vocab=8)(tokens, terms, seg, pos, pairs=3, group=group))


def test_spelling_only_pair_table_uses_no_writer_terms():
    sp_tok = np.array([1, 5, 6, 2, 1, 7, 2])
    offsets = np.array([0, 4, 7])
    t = PairTable.from_spellings(sp_tok, offsets, np.array([1, 0, 1]))
    tokens, terms, seg, pos = t.gather(torch.tensor([2, 1]))
    assert tokens.tolist() == [7, 2, 5, 6, 2]
    assert seg.tolist() == [0, 0, 1, 1, 1] and pos.tolist() == [0, 1, 0, 1, 2]
    assert not terms.any()
