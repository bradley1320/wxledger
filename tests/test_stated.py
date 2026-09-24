"""Stated questions: an ocean link asked once, as written down beforehand.

The engine underneath is ocean's and is tested there; what is tested here is
what stated adds -- the question grammar, the one-sided null, an answer for
every question including the ones the area cannot answer, and the CLI rules
that keep a stated result from being replaced by anything else. Then the
measurement harness behind WXLEDGER_SLOW=1, whose numbers stated.METHOD quotes:

    WXLEDGER_SLOW=1 uv run pytest tests/test_stated.py -k "calibration or power" -s
"""

from __future__ import annotations

import json
import os

import duckdb
import numpy as np
import pytest

from tests.test_cli import _seed, offline  # noqa: F401 -- offline is a fixture
from tests.test_ocean import (
    BASE,
    _index,
    _null_draw,
    _sel,
    _store_with_temperatures,
    _wilson,
)
from wxledger import cli, ocean, stated, store
from wxledger.cli import main

NIGHTS = "tmin_mean_SON:gulf_of_mexico:SON:+"
SLOW = os.environ.get("WXLEDGER_SLOW") == "1"
slow = pytest.mark.skipif(not SLOW, reason="set WXLEDGER_SLOW=1 to run the measurement harness")


# ------------------------------------------------------------------ grammar


def test_a_question_reads_back_as_it_was_asked():
    q = stated.parse_question("tmax_mean_SON:north_atlantic:MAM:+")
    assert (q.series, q.region, q.season, q.offset, q.sign) == (
        "tmax_mean_SON",
        "north_atlantic",
        "MAM",
        0,
        1,
    )
    assert q.lag_label == "MAM same year"
    back = stated.parse_question(" prcp_total : nino34 : DJF-1 : - ")
    assert (back.offset, back.sign, back.lag_label) == (1, -1, "DJF previous year")
    assert back.spec == "prcp_total:nino34:DJF-1:-"
    assert stated.parse_question(back.spec) == back


@pytest.mark.parametrize(
    ("spec", "says"),
    [
        ("tmin_mean_SON:gulf_of_mexico:SON", "expected SERIES:REGION:SEASON[-1]:SIGN"),
        ("tmin_mean_XYZ:gulf_of_mexico:SON:+", "unknown series"),
        ("tmin_mean_SON:gulf:SON:+", "unknown basin"),
        ("tmin_mean_SON:gulf_of_mexico:JUL:+", "the lag is an ocean season"),
        ("tmin_mean_SON:gulf_of_mexico:SON-2:+", "the lag is an ocean season"),
        ("tmin_mean_SON:gulf_of_mexico:SON:up", "the sign stated beforehand is + or -"),
    ],
)
def test_a_malformed_question_says_what_would_have_been_right(spec, says):
    with pytest.raises(ValueError, match=r".*") as err:
        stated.parse_question(spec)
    assert says in str(err.value)


def test_the_same_question_twice_is_refused():
    with pytest.raises(ValueError, match="twice"):
        stated.parse_questions([NIGHTS, "tmin_mean_SON:gulf_of_mexico:SON:-"])
    # the same series and basin at another lag is another question
    assert len(stated.parse_questions([NIGHTS, "tmin_mean_SON:gulf_of_mexico:SON-1:+"])) == 2


# ---------------------------------------------------------------- the null


def test_a_stated_sign_is_one_tail_of_the_same_null():
    """One-sided in the stated direction: about half the two-sided p for a
    correlation that way, and nothing at all for one the other way. The
    two-sided default must stay exactly what it was."""
    idx = _index(n=90, first=1930, seed=11)
    cand = ocean.build_candidates(idx, np.arange(1940, 2010))
    one = cand.only(cand.labels.index("SON same year"))
    # A local series built to correlate +0.25 with the basin exactly, so the
    # p-values below resolve with thousands of draws rather than sit at a floor.
    xz = ocean._z(ocean._row_detrend(one.cut(one.channels))[0])
    noise = ocean._detrend(np.random.default_rng(3).standard_normal(xz.size))
    noise = ocean._z(noise - (noise @ xz / xz.size) * xz)
    lz = ocean._z(0.25 * xz + np.sqrt(1 - 0.25**2) * noise)
    r = float((ocean._row_z(ocean._row_detrend(one.cut(one.channels))) @ lz / lz.size)[0])
    assert r == pytest.approx(0.25, abs=1e-9)
    two, _ = ocean._null_p(lz, one, r, n_start=4000, seed=5)
    up, _ = ocean._null_p(lz, one, r, n_start=4000, seed=5, direction=1)
    down, _ = ocean._null_p(lz, one, r, n_start=4000, seed=5, direction=-1)
    assert up == pytest.approx(two / 2, rel=0.3)
    assert down > 0.9
    assert ocean._null_p(lz, one, r, n_start=4000, seed=5, direction=0) == (two, 4000)
    with pytest.raises(ValueError, match="direction"):
        ocean._null_p(lz, one, r, n_start=10, seed=5, direction=2)


# ------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def nights_store(tmp_path_factory):
    return _store_with_temperatures(tmp_path_factory.mktemp("stated"), night=2.0, day=0.0)


def _ask(con, *specs):
    return stated.run(
        con,
        _sel(stations=("T1", "T2", "T3", "T4")),
        min_years=30,
        questions=specs,
        n_sur=800,
        n_sur_max=3200,
        baseline=BASE,
    )


def test_a_true_stated_link_is_confirmed_and_split_by_day_and_night(nights_store):
    (f,) = _ask(nights_store, NIGHTS)
    ev = f.evidence
    assert ev["asked"] and ev["confirmed"], ev
    assert f.title.startswith("Stated beforehand and confirmed: autumn (SON) mean daily low")
    assert ev["n_within_run"] == 1 and ev["q_within_run"] <= stated.CONFIRM_Q
    assert "One-sided p" in f.detail and "no lag search" in f.detail
    # beside a temperature question, the day-night description, in degrees
    dn = ev["day_night"]
    assert dn["built"] and dn["range"]["r"] < -0.5, dn
    # the lag was stated, not searched for, and the text must not say otherwise
    assert "the lag is the one stated beforehand" in f.detail
    assert "search chose" not in f.detail
    assert ("before about 1950" in f.detail) == (ev["first_year"] < 1950)
    json.dumps(ev, allow_nan=False)


def test_the_wrong_stated_sign_is_a_failure_to_confirm_not_a_reverse_finding(nights_store):
    (f,) = _ask(nights_store, "tmin_mean_SON:gulf_of_mexico:SON:-")
    ev = f.evidence
    assert ev["asked"] and not ev["confirmed"]
    assert ev["r"] > 0 and ev["p_value"] > 0.5
    assert f.title.startswith("Stated beforehand, not confirmed")
    assert "not a finding in reverse" in f.detail


def test_every_question_is_answered_even_when_the_area_cannot(nights_store):
    """A temperature-only store has no precipitation, and the synthetic ocean
    has no Nino 3.4 cells: both questions come back as not asked, with the
    reason, and never simply go missing. They do not join the family."""
    found = _ask(
        nights_store,
        NIGHTS,
        "prcp_total_SON:gulf_of_mexico:SON:+",
        "tmin_mean_SON:nino34:SON:+",
    )
    assert len(found) == 3
    by_series = {(f.evidence["series"], f.evidence["region"]): f for f in found}
    prcp = by_series[("prcp_total_SON", "gulf_of_mexico")]
    nino = by_series[("tmin_mean_SON", "nino34")]
    for f in (prcp, nino):
        assert f.p_value is None and not f.evidence["asked"]
        assert f.title.startswith("Stated beforehand, could not be asked")
        assert "Not asked:" in f.detail
    assert "cannot build" in prcp.evidence["reason"]
    assert "fetch --sst" in nino.evidence["reason"]
    answered = by_series[("tmin_mean_SON", "gulf_of_mexico")]
    assert answered.evidence["n_within_run"] == 1
    assert len({f.finding_id for f in found}) == 3


# --------------------------------------------------------------------- CLI


def test_stated_is_never_in_all_but_is_a_known_detector():
    assert "stated" not in cli.DETECTORS
    assert "stated" not in cli._wanted_detectors("all")[0]
    assert cli._wanted_detectors("stated") == (["stated"], [])


@pytest.mark.parametrize(
    ("argv", "says"),
    [
        (["--detectors", "trend", "--ask", NIGHTS], "--ask is for --detectors stated"),
        (["--detectors", "stated"], "needs at least one --ask"),
        (["--detectors", "stated,ocean", "--ask", NIGHTS], "stated runs alone"),
        (["--detectors", "stated", "--ask", "tmin_mean_SON:gulf:SON:+"], "unknown basin"),
    ],
)
def test_a_misused_ask_exits_two_before_anything_resolves(tmp_path, offline, capsys, argv, says):  # noqa: F811
    rc = main(["scan", "--state", "AR", "--data-dir", str(tmp_path), *argv])
    assert rc == 2
    assert says in capsys.readouterr().err


def test_a_stated_result_is_not_replaced_by_other_questions(tmp_path, offline, capsys):  # noqa: F811
    """The seeded store has no daily data and no ocean, so both questions are
    answered as not asked -- which is exactly what must still be written, and
    what a second scan asking something else must not quietly replace."""
    _seed(tmp_path).close()
    base = ["scan", "--state", "AR", "--data-dir", str(tmp_path), "--detectors", "stated"]
    assert main([*base, "--ask", NIGHTS]) == 0
    out = capsys.readouterr().out
    assert "stated: 1 candidate(s) (0 tested), 1 written" in out
    con = duckdb.connect(str(tmp_path / store.DB_NAME), read_only=True)
    (params,) = con.execute("SELECT params FROM scan_params WHERE detector = 'stated'").fetchone()
    assert json.loads(params)["ask"] == [NIGHTS]
    con.close()
    other = "tmax_mean_SON:north_atlantic:MAM:+"
    assert main([*base, "--ask", other]) == 2
    assert "refusing to replace 1 finding(s)" in capsys.readouterr().err
    # the same questions again are an ordinary re-scan
    assert main([*base, "--ask", NIGHTS]) == 0


# --------------------------------------------------------- measurement harness


def _stated_score(local, chan, *, seed, n_max):
    """What stated.run does between a series and its p, for the question
    'this local series rises with the basin's JJA, same year'. chan is
    (4, n_years + 1) in DJF, MAM, JJA, SON order, starting a year before the
    local series so the previous-year candidates exist too."""
    years = np.arange(2000, 2000 + local.size)
    index = {
        s: (np.arange(1999, 1999 + chan.shape[1]), chan[k])
        for k, s in enumerate(("DJF", "MAM", "JJA", "SON"))
    }
    cand = ocean.build_candidates(index, years)
    one = cand.only(cand.labels.index("JJA same year"))
    lz = ocean._z(ocean._detrend(local[cand.local_keep]))
    r = float((ocean._row_z(ocean._row_detrend(one.cut(one.channels))) @ lz / lz.size)[0])
    p, _ = ocean._null_p(lz, one, r, n_start=ocean.N_SUR_START, n_max=n_max, seed=seed, direction=1)
    return r, p


@slow
def test_stated_calibration():
    """1,200 draws with no link planted, through the stated test exactly: one
    lag, one-sided, escalation included. Reported in stated.METHOD. Same basin
    and local generator as ocean's harness, and the same two gates."""
    draws = int(os.environ.get("WXLEDGER_DRAWS", "1200"))
    phis = (0.0, 0.3, 0.6, 0.85)
    tally = {phi: [0, 0] for phi in phis}
    hits = 0
    ps = []
    for d in range(draws):
        phi = phis[d % len(phis)]
        local, chan = _null_draw(np.random.default_rng(70_000 + d), 80, phi, trend_per_decade=0.25)
        _r, p = _stated_score(local, chan, seed=d, n_max=ocean.N_SUR_MAX)
        ps.append(p)
        hit = p < 0.05
        hits += hit
        tally[phi][0] += hit
        tally[phi][1] += 1
    lo, hi = _wilson(hits, draws)
    print()
    print(f"draws={draws}, one lag, one-sided, 2000 surrogates escalating to {ocean.N_SUR_MAX}")
    print(f"p<0.05: {hits}/{draws} = {hits / draws:.4f} [{lo:.4f}, {hi:.4f}]")
    for phi in phis:
        k, m = tally[phi]
        wlo, whi = _wilson(k, m)
        print(f"  local lag-1 {phi}: {k}/{m} = {k / m:.4f} [{wlo:.4f}, {whi:.4f}]")
    print(f"mean p {np.mean(ps):.4f} (0.5 under a well-calibrated null)")
    assert lo <= 0.075, (lo, hi)
    assert hi <= 0.085, (lo, hi)
    assert 0.45 <= float(np.mean(ps)) <= 0.55, float(np.mean(ps))


@slow
def test_stated_power():
    """A calibrated test can be calibrated because it is deaf. The same planted
    couplings as ocean's power probe, asked the stated way: one lag, the right
    sign stated. Reported in stated.METHOD."""
    draws = int(os.environ.get("WXLEDGER_POWER_DRAWS", "60"))
    print()
    for coupling in (0.2, 0.3, 0.45):
        found = 0
        rs = []
        for d in range(draws):
            local, chan = _null_draw(np.random.default_rng(90_000 + d), 80, 0.3, 0.25)
            driver = chan[2, 1 : local.size + 1]  # JJA, same year
            local = local / local.std() + coupling * driver / driver.std()
            # No escalation: it only fires below p = 21/2001, where the p < 0.05
            # decision is already made.
            r, p = _stated_score(local, chan, seed=d, n_max=ocean.N_SUR_START)
            rs.append(r)
            found += p < 0.05
        lo, hi = _wilson(found, draws)
        print(
            f"coupling {coupling}: median r {np.median(rs):.2f}, "
            f"found {found}/{draws} = {found / draws:.3f} [{lo:.3f}, {hi:.3f}]"
        )
