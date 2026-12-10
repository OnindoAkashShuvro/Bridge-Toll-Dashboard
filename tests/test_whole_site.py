"""Whole-site tests: every corridor mode, every tab's options and the main controls, run headless.

Run:  python tests/test_whole_site.py     (web services replaced by stand-ins, as in test_search_mode.py)
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_search_mode as T  # noqa: E402  (sets up paths and the stand-ins)
from streamlit.testing.v1 import AppTest  # noqa: E402
import streamlit as st  # noqa: E402

APP = os.path.join(T.ROOT, "app.py")
fails = []


def check(name, at):
    exc = [e.value for e in at.exception]
    print(f"[{'ok' if not exc else 'FAIL'}] {name}" + ("" if not exc else f": {exc[0][:300]}"))
    if exc:
        fails.append(name)
    return at


def fresh(setup=None):
    T.install(**(setup or dict(search=T.pick(T.STD))))
    st.cache_data.clear()
    return AppTest.from_file(APP, default_timeout=900).run()


def each_option(at, kind, label, name):
    """Set every option of a widget, looking the widget up again after each rerun (references go stale)."""
    find = lambda: [w for w in getattr(at, kind) if w.label == label]
    if not find():
        return
    for v in list(find()[-1].options):
        find()[-1].set_value(v).run()
        check(f"{name} {str(v)[:40]}", at)


t0 = time.time()
# --- calibrated corridor: every option on every tab
at = check("Pensacola corridor, defaults", fresh())
radio = lambda at, label: [r for r in at.radio if r.label == label]
sel = lambda at, label: [s for s in at.selectbox if s.label == label]
each_option(at, "radio", "Objective", "When to toll, objective")
for src in list(radio(at, "Population growth from")[0].options):
    radio(at, "Population growth from")[0].set_value(src).run()
    check(f"Census tract map, growth from {src}", at)
    each_option(at, "selectbox", "Show on the map", "   map variable")
each_option(at, "selectbox", "Background", "Census tract map background")
each_option(at, "selectbox", "Objective", "Census tract map objective")
for lbl in [n.label for n in at.number_input if n.label.startswith("Growth, ")][:2]:
    [n for n in at.number_input if n.label == lbl][0].set_value(25.0).run()
    check(f"{lbl} = 25%", at)
for i in range(2):
    [b for b in at.button if b.label.startswith("Save this run")][0].click().run()
    check(f"Compare runs: save {i + 1}", at)
for key in [d.key for d in at.checkbox if d.key and d.key.startswith("show_")]:
    [d for d in at.checkbox if d.key == key][0].uncheck().run(); check(f"hide decision-maker {key}", at)
radio(at, "Planning horizon")[0].set_value("Finite").run()
check("finite horizon", at)
radio(at, "Planning horizon")[0].set_value("Infinite").run()
for lbl, val in (("Interest rate r (%)", 11.0), ("Present bias ε (1 = none)", 0.0)):
    [s_ for s_ in at.slider if s_.label == lbl][0].set_value(val).run(); check(f"{lbl} = {val}", at)
each_option(at, "selectbox", "Toll on the Garcon Point Bridge", "Garcon toll")
vm = radio(at, "Value of time")
if vm:
    vm[0].set_value("From hourly wage").run(); check("value of time from wage", at)

# --- enter another corridor (template data)
at = fresh()
radio(at, "Which bridges?")[0].set_value("Enter another corridor").run()
check("Enter another corridor, defaults", at)

# --- search mode: all edge cases
print(f"(calibrated and manual modes: {time.time() - t0:.0f} s)")
ok = [T.run_case(*c) for c in T.CASES]
print(f"\nwhole-site checks failed: {len(fails)}; search cases passed: {sum(ok)} of {len(ok)}")
sys.exit(0 if not fails and all(ok) else 1)
