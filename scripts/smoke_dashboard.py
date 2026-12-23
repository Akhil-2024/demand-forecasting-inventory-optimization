"""Programmatically exercise dashboard filters and the optimizer form."""
from streamlit.testing.v1 import AppTest
at=AppTest.from_file("app.py",default_timeout=40).run()
def check(label):
    assert not at.exception,[e.message for e in at.exception]
    print(label+": PASS")
check("Initial dashboard loaded")
next(w for w in at.selectbox if w.label=="Product").set_value("20725").run()
check("SKU filter")
next(w for w in at.radio if w.label=="Evaluation period").set_value("validation").run()
check("Validation filter")
next(w for w in at.number_input if w.label=="Lost sale / unit").set_value(5.0)
next(w for w in at.button if w.label=="Optimize scenario").click().run(timeout=40)
check("Editable optimization scenario")
assert "£5.00/unit" in " ".join([str(x.value) for x in at.caption])
print("Scenario controls applied: PASS")
