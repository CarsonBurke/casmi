from scripts.denovo.admission import issue


def test_fill_vacancies_preserves_every_issued_position():
    stock = list(range(23))
    assert issue(stock, [0, 30, 30, 31, 32]) == [*stock, 30, 31]
    assert issue([*stock, 23, 24], [30, 31]) == list(range(25))
    assert issue([], [30, 30, 31]) == [30, 31]


def test_reserved_suffix_only_evicts_as_many_keys_as_written():
    stock = list(range(25))
    assert issue(stock, [24, 30, 30, 31], 4) == [*stock[:21], 30, 31, 21, 22]
    assert issue(stock, [24, 30], 1) == [*stock[:24], 30]
    assert issue(stock, [0, 23, 24], 4) == stock
