from streamlit.testing.v1 import AppTest
from pathlib import Path
import io
from PIL import Image

def test_pages():
    a = AppTest.from_file("app.py", default_timeout=100).run()
    assert not a.exception and len(a.button)==6
    a.button(key="sample1").click().run()
    assert not a.exception and a.subheader[0].value=="Agricultural"
    assert a.session_state["patch_result"][1] is not None
    a.selectbox[0].select("Upload").run()
    data = Path("assets/patch3.png").read_bytes()
    a.get("file_uploader")[0].upload("test.png",data,"image/png").run()
    assert a.subheader[0].value=="Non-agricultural"
    a.radio[0].set_value("Model comparison").run()
    assert not a.exception and len(a.table)==4
    a.radio[0].set_value("Land coverage").run()
    im = Image.new("RGB",(65,64))
    im.paste(Image.open("assets/patch1.png"))
    buf = io.BytesIO()
    im.save(buf,format="PNG")
    a.get("file_uploader")[0].upload("scene.png",buf.getvalue(),"image/png").run()
    a.button[0].click().run()
    assert not a.exception and len(a.get("download_button"))==2
    assert len(a.session_state["scan_data"][0][0])==2
    a.radio[0].set_value("Land change").run()
    a.get("file_uploader")[0].upload("before.png",data,"image/png")
    a.get("file_uploader")[1].upload("after.png",Path("assets/patch1.png").read_bytes(),"image/png").run()
    a.button[0].click().run()
    assert not a.exception and len(a.get("download_button"))==2
    assert [m.value for m in a.metric]==["0.00%","100.00%","100.00%","0.00%"]
    a.radio[0].set_value("Dashboard").run()
    assert a.metric[0].value=="4"
    print("All pages passed")

if __name__ == "__main__":
    test_pages()

def test_area():
    import numpy as np
    from analysis_tools import summarize, report
    boxes = [(0,0,64,64),(64,0,65,64)]
    first = boxes, np.array([[0,1],[1,0]])
    last = boxes, np.array([[1,0],[0,1]])
    stats, overlay, csv = summarize(Image.new("RGB",(65,64)), first, last)
    assert stats == {"Earlier":64/65,"Later":1/65,"Gain":1/65,"Loss":64/65}
    assert "data:image/jpeg;base64," in report(stats, overlay, "test", 2)
    assert len(csv.splitlines())==3

if __name__ == "__main__":
    test_area()
    print("Area and report passed")
