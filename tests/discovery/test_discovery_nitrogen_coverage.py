from scripts.discovery.nitrogen_coverage import count_no, no_formula


def test_literal_no_counts():
    assert count_no("[Na+].[O-]C(=O)Nc1cc[nH]c1") == no_formula("C5H6N2NaO2")
    assert count_no("[Ni]O[Os]ONN") == no_formula("N2NiO2Os")
    assert count_no("[14NH3+]C1CO1") == no_formula("C2H6NO")
    assert count_no("c1oncc1") == no_formula("C3H3NO")
