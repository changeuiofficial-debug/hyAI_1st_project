"""발표용 슬라이드를 만드는 파일입니다.

1장은 왜 랜덤포레스트인가, 이어서 위치 중요도, 위치별 중요도, 단계 중요도를 넣습니다.
코드 실행과 로컬 서버 화면에서 결과를 확인하는 방법을 넣고,
마지막에는 정상 행에서 관측된 센서별 정상 범위 표를 넣습니다.
그림은 학습이 끝난 뒤 outputs에 저장한 파일을 씁니다.
"""

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SLIDE_WIDTH = 13.333
SLIDE_HEIGHT = 7.5


def _set_run_font(run, size, bold=False, color=(34, 34, 34)):
    """한글이 깨지지 않게 맑은 고딕을 지정한다."""
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = "Malgun Gothic"
    run.font.color.rgb = RGBColor(*color)
    properties = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        node = properties.find(qn(tag))
        if node is None:
            node = properties.makeelement(qn(tag), {})
            properties.append(node)
        node.set("typeface", "Malgun Gothic")


def _add_title(slide, text):
    """슬라이드 위쪽에 제목을 넣는다."""
    title_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.22), Inches(12.1), Inches(0.62))
    title_frame = title_box.text_frame
    title_frame.clear()
    title_run = title_frame.paragraphs[0].add_run()
    title_run.text = text
    _set_run_font(title_run, 28, bold=True)


def _add_caption(slide, text):
    """슬라이드 아래쪽에 한 줄 설명을 넣는다."""
    caption_box = slide.shapes.add_textbox(Inches(0.7), Inches(6.85), Inches(11.9), Inches(0.45))
    caption_frame = caption_box.text_frame
    caption_frame.word_wrap = True
    caption_frame.clear()
    paragraph = caption_frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    caption_run = paragraph.add_run()
    caption_run.text = text
    _set_run_font(caption_run, 14, color=(40, 70, 100))


def _fit_picture(slide, image_path, top, max_width, max_height):
    """그림 비율을 유지한 채 슬라이드 가운데에 넣는다."""
    with Image.open(image_path) as image:
        width_px, height_px = image.size
    aspect = width_px / height_px
    if max_width / aspect <= max_height:
        pic_width = max_width
        pic_height = max_width / aspect
    else:
        pic_height = max_height
        pic_width = max_height * aspect
    left = (SLIDE_WIDTH - pic_width) / 2
    slide.shapes.add_picture(str(image_path), Inches(left), Inches(top), Inches(pic_width), Inches(pic_height))


def _add_chart_slide(presentation, title, image_path, caption):
    """제목, 그림, 한 줄 설명이 있는 슬라이드를 추가한다."""
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    _add_title(slide, title)
    _fit_picture(slide, image_path, top=0.92, max_width=12.1, max_height=5.75)
    _add_caption(slide, caption)


def _add_text_slide(presentation, title, lines):
    """제목 아래에 확인 방법 문장을 여러 줄로 넣는다."""
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    _add_title(slide, title)
    box = slide.shapes.add_textbox(Inches(0.7), Inches(1.0), Inches(11.95), Inches(6.15))
    frame = box.text_frame
    frame.word_wrap = True
    frame.clear()
    for index, (text, size, bold, color) in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(5)
        run = paragraph.add_run()
        run.text = text
        _set_run_font(run, size, bold=bold, color=color)


def _normal_range_rows():
    """정상으로 기록된 행에서 센서별 최솟값, 최댓값, 중앙값, 5~95% 구간을 구한다."""
    import pandas as pd

    from src.config import FEATURE_COLUMNS, FEATURE_KO, TEST_CSV, TRAIN_CSV

    frame = pd.concat([pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)], ignore_index=True)
    normal = frame[frame["Label"] == "NORMAL"]
    names = dict(FEATURE_KO)
    names["kW"] = "전력 (kW)"
    names["COP"] = "성능계수 COP"
    rows = []
    for column in FEATURE_COLUMNS + ["kW", "COP"]:
        values = normal[column]
        rows.append(
            [
                column,
                names[column],
                f"{values.min():.3f}",
                f"{values.max():.3f}",
                f"{values.median():.3f}",
                f"{values.quantile(0.05):.3f} ~ {values.quantile(0.95):.3f}",
            ]
        )
    return len(normal), rows


def _add_normal_range_slide(presentation):
    """정상 범위 표를 슬라이드에 넣는다."""
    count, rows = _normal_range_rows()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    _add_title(slide, "센서별 정상 범위")

    headers = ["열", "센서", "정상 최솟값", "정상 최댓값", "정상 중앙값", "정상 5~95%"]
    table_shape = slide.shapes.add_table(
        len(rows) + 1,
        len(headers),
        Inches(0.7),
        Inches(0.95),
        Inches(11.9),
        Inches(5.55),
    )
    table = table_shape.table
    widths = [1.7, 3.3, 1.55, 1.55, 1.55, 2.25]
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)

    for col, text in enumerate(headers):
        cell = table.cell(0, col)
        cell.text = text
    for row_index, row in enumerate(rows, start=1):
        for col, text in enumerate(row):
            table.cell(row_index, col).text = text

    for row_index in range(len(rows) + 1):
        table.rows[row_index].height = Inches(0.24)
        for col in range(len(headers)):
            cell = table.cell(row_index, col)
            cell.margin_top = Inches(0.01)
            cell.margin_bottom = Inches(0.01)
            if row_index == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(40, 70, 100)
            for paragraph in cell.text_frame.paragraphs:
                if col >= 2:
                    paragraph.alignment = PP_ALIGN.RIGHT
                for run in paragraph.runs:
                    _set_run_font(
                        run,
                        11,
                        bold=row_index == 0,
                        color=(255, 255, 255) if row_index == 0 else (34, 34, 34),
                    )

    caption = (
        f"학습·시험 데이터에서 정상(NORMAL)으로 기록된 {count:,}행의 관측 범위입니다. "
        "센서 하나의 범위를 벗어나면 경고 후보로 볼 수 있지만, 고장 행도 이 범위 안에 들어오는 경우가 많습니다."
    )
    _add_caption(slide, caption)


def save_why_forest_slide(
    chart_path,
    conclusion: str,
    path,
    location_importance_path=None,
    by_fault_importance_path=None,
    severity_importance_path=None,
):
    """비교 그래프와 센서 중요도 그림을 슬라이드로 저장한다."""
    presentation = Presentation()
    presentation.slide_width = Inches(SLIDE_WIDTH)
    presentation.slide_height = Inches(SLIDE_HEIGHT)

    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    _add_title(slide, "왜 랜덤포레스트인가")
    _fit_picture(slide, chart_path, top=0.95, max_width=10.4, max_height=5.05)
    conclusion_box = slide.shapes.add_textbox(Inches(0.7), Inches(6.2), Inches(11.9), Inches(0.9))
    conclusion_frame = conclusion_box.text_frame
    conclusion_frame.word_wrap = True
    conclusion_frame.clear()
    paragraph = conclusion_frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    conclusion_run = paragraph.add_run()
    conclusion_run.text = conclusion
    _set_run_font(conclusion_run, 18, bold=True, color=(40, 70, 100))

    if location_importance_path is not None:
        _add_chart_slide(
            presentation,
            "고장 위치 모델의 센서 중요도",
            location_importance_path,
            "네 위치를 한 모델이 나눌 때 전체적으로 많이 쓴 센서입니다.",
        )
    if by_fault_importance_path is not None:
        _add_chart_slide(
            presentation,
            "고장 위치별 센서 중요도",
            by_fault_importance_path,
            "열마다 해당 고장 위치인지 판단할 때 많이 참고한 센서입니다.",
        )
    if severity_importance_path is not None:
        _add_chart_slide(
            presentation,
            "고장 단계 모델의 센서 중요도",
            severity_importance_path,
            "고장 행에서 SL1부터 SL4까지 단계를 나눌 때 많이 쓴 센서입니다.",
        )

    body = (34, 34, 34)
    accent = (40, 70, 100)
    _add_text_slide(
        presentation,
        "코드 실행으로 확인하기",
        [
            ("확인할 때는 이미 저장된 모델과 시험 CSV를 씁니다. train.py는 실행하지 않습니다.", 16, False, body),
            ("프로젝트 폴더의 터미널에서 아래 명령을 실행합니다.", 16, False, body),
            ("uv sync", 16, True, accent),
            ("uv run python -m src.diagnose", 16, True, accent),
            ("이 명령은 저장된 모델 outputs/model.joblib 을 불러, dataset/test/test.csv 의 센서 19개만 넣습니다.", 15, False, body),
            ("기본 입력 경로는 src/config.py 의 TEST_CSV 에 저장되어 있습니다.", 15, False, body),
            ("터미널에서 보는 곳", 16, True, body),
            ("첫 줄 입력 파일: 이번 실행에서 읽은 CSV 경로입니다.", 15, False, body),
            ("가운데 표: 행 번호, 고장 유형, 고장 심각도가 800행 출력됩니다.", 15, False, body),
            ("고장 유형은 정상, 응축기 유량 감소, 불응축 가스, 냉매 누설입니다. 정상은 SL0입니다.", 15, False, body),
            ("맨 아래: 고장 유형별 행 수와 결과 저장 위치가 나옵니다.", 15, False, body),
            ("같은 결과는 프로젝트 폴더의 outputs/diagnose_results.csv 에도 저장됩니다.", 15, False, body),
            ("다른 CSV를 쓰려면 uv run python -m src.diagnose 파일경로 를 붙입니다.", 15, False, body),
        ],
    )
    _add_text_slide(
        presentation,
        "로컬 서버 화면으로 확인하기",
        [
            ("화면도 저장된 모델과 outputs 결과를 보여 줍니다. train.py는 실행하지 않습니다.", 16, False, body),
            ("프로젝트 폴더의 터미널에서 아래 명령을 실행합니다.", 16, False, body),
            ("uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8766", 15, True, accent),
            ("브라우저에서 http://127.0.0.1:8766 을 엽니다. 자동으로 안 열리면 이 주소를 직접 입력합니다.", 15, False, body),
            ("화면을 끝낼 때는 이 명령을 실행한 터미널에서 Ctrl+C 를 누릅니다.", 15, False, body),
            ("화면에서 보는 곳", 16, True, body),
            ("예측 확인 탭: 시험 CSV 800행의 모델 위치와 단계, 위치·단계 순위와 확률을 봅니다.", 15, False, body),
            ("행 번호를 고르면 그 행의 고장 유형, 고장 심각도, 전체 순위가 나옵니다.", 15, False, body),
            ("모델 성능 탭: 시험 정확도, 모델별 비교표, 혼동행렬, 센서 중요도 그림 세 장을 봅니다.", 15, False, body),
            ("데이터 구성 탭: 학습 행 수와 시험 행 수를 봅니다.", 15, False, body),
            ("센서 변화 탭: 고장별 센서 중앙값을 봅니다. 설비 그림 탭: 그림을 누르면 센서 숫자가 바뀝니다.", 15, False, body),
            ("화면을 켜지 않고 그림만 보려면 프로젝트 폴더의 outputs 폴더를 엽니다.", 15, False, body),
        ],
    )
    _add_normal_range_slide(presentation)
    presentation.save(path)
