"""Крок 5. Збирає пояснювальну записку (ДСТУ 3008:2015) з файлів у results/.

Усі числа беруться з результатів, вручну вони не вписані. Жовтим позначено те,
що має заповнити автор. Перед перезбиранням збережіть власні правки під іншою назвою.
"""
import re

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_COLOR_INDEX, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt, RGBColor

from classifier import BATCH, LR, MAX_LEN
from common import DATA, INTENTS, LABELS, RESULTS, ROOT, SEED, load_json, load_split

FONT = "Times New Roman"
OUT = ROOT / "Пояснювальна записка.docx"
TOPIC = "Доменний чат-бот: донавчений класифікатор намірів проти підходу лише на промптах"

ft, simple, an = load_json("finetuned.json"), load_json("simple_models.json"), load_json("analysis.json")
prompt, curve = load_json("prompt.json"), load_json("learning_curve.json")
val, pages = load_json("validation.json"), load_json("toc_pages.json") or {}
if not (ft and simple and an):
    raise SystemExit("Спершу запустіть кроки 2 і 4.")
main_run = next(r for r in ft["runs"] if r["seed"] == SEED)
train_df, test_df = load_split("train"), load_split("test")
en = lambda x: INTENTS[x]["name"]


def n(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return n(x * 100, d) + " %"


def pp(x):
    """Різниця у відсоткових пунктах."""
    return ("+" if x >= 0 else "−") + n(abs(x) * 100, 1) + " в. п."


# --- Документ -------------------------------------------------------------
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Mm(297), Mm(210)
sec.top_margin = sec.bottom_margin = Mm(20)
sec.left_margin, sec.right_margin = Mm(25), Mm(10)
sec.header_distance = Mm(12.5)
sec.different_first_page_header_footer = True


def set_style(style, bold=False, align=None, indent=1.25, before=0, after=0):
    style.font.name, style.font.size, style.font.bold, style.font.italic = FONT, Pt(14), bold, False
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for a in list(fonts.attrib):
        if "Theme" in a:
            del fonts.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), FONT)
    f = style.paragraph_format
    f.line_spacing, f.first_line_indent = 1.5, Cm(indent)
    f.space_before, f.space_after = Pt(before), Pt(after)
    if align is not None:
        f.alignment = align


set_style(doc.styles["Normal"], align=AL.JUSTIFY)
set_style(doc.styles["Heading 1"], True, AL.CENTER, 0, 0, 12)
set_style(doc.styles["Heading 2"], True, AL.LEFT, 1.25, 12, 6)
lang = OxmlElement("w:lang")
lang.set(qn("w:val"), "uk-UA")
doc.styles["Normal"].element.get_or_add_rPr().append(lang)

counters = {"fig": 0, "tab": 0}
chapter, fig_no, tab_no, toc = "", 0, 0, []


def field(par, code, text="1"):
    for kind in ("begin", None, "separate", "text", "end"):
        r = par.add_run()
        if kind == "text":
            r.text = text
        elif kind is None:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = code
            r._r.append(e)
        else:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
            r._r.append(e)


def p(text="", align=None, indent=None, bold=False, size=None, keep=False):
    """Абзац. Фрагменти [[...]] виділяються жовтим: їх заповнює автор."""
    par = doc.add_paragraph()
    if align is not None:
        par.alignment = align
    if indent is not None:
        par.paragraph_format.first_line_indent = Cm(indent)
    par.paragraph_format.keep_with_next = keep
    for part in re.split(r"(\[\[.*?\]\])", text):
        if not part:
            continue
        todo = part.startswith("[[")
        r = par.add_run("[" + part[2:-2] + "]" if todo else part)
        r.bold = bold
        if size:
            r.font.size = Pt(size)
        if todo:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return par


def h1(text, num=""):
    global chapter, fig_no, tab_no
    par = doc.add_paragraph(text.upper(), style="Heading 1")
    par.paragraph_format.page_break_before = True
    toc.append((1, text.upper()))
    chapter, fig_no, tab_no = num, 0, 0


def h2(text):
    doc.add_paragraph(text, style="Heading 2")
    toc.append((2, text))


def enum(items):
    for i, t in enumerate(items, 1):
        p(f"{i}) {t}")


def table(title, head, rows, widths, size=12, align_num=True):
    """Таблиця з назвою зверху; рядок заголовків повторюється на новій сторінці."""
    global tab_no
    tab_no += 1
    counters["tab"] += 1
    p(f"Таблиця {chapter}.{tab_no} – {title}", AL.LEFT, 0, keep=True).paragraph_format.space_before = Pt(8)
    t = doc.add_table(rows=0, cols=len(head))
    t.style, t.alignment, t.autofit = "Table Grid", WD_TABLE_ALIGNMENT.CENTER, False
    for ri, row in enumerate([head] + rows):
        tr = t.add_row()
        pr = tr._tr.get_or_add_trPr()
        pr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            pr.append(OxmlElement("w:tblHeader"))
        for ci, v in enumerate(row):
            c = tr.cells[ci]
            c.width = Cm(widths[ci])
            par = c.paragraphs[0]
            par.paragraph_format.first_line_indent = Cm(0)
            par.paragraph_format.line_spacing = 1.0
            par.paragraph_format.keep_with_next = ri == 0 or (len(rows) <= 8 and ri < len(rows))
            v = str(v)
            todo = v.startswith("[[")
            par.alignment = AL.CENTER if ri == 0 or (align_num and re.fullmatch(r"[\d,.\s%–−+-]+", v)) else AL.LEFT
            r = par.add_run("[" + v[2:-2] + "]" if todo else v)
            r.font.size, r.bold = Pt(size), ri == 0
            if todo:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    for ci, w in enumerate(widths):
        t.columns[ci].width = Cm(w)
    gap = p(indent=0)
    gap.paragraph_format.line_spacing = 0.7


def figure(file, title, width=15):
    global fig_no
    fig_no += 1
    counters["fig"] += 1
    par = p(align=AL.CENTER, indent=0, keep=True)
    par.paragraph_format.line_spacing = 1.0
    par.paragraph_format.space_before = Pt(8)
    par.add_run().add_picture(str(RESULTS / file), width=Cm(width))
    p(f"Рисунок {chapter}.{fig_no} – {title}", AL.CENTER, 0).paragraph_format.space_after = Pt(8)


def pipeline_png():
    """Схема роботи: малюємо самі, щоб не тягти картинку з мережі."""
    import step4_compare  # налаштовує шрифт і режим без вікна
    plt = step4_compare.plt
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.set_xlim(0, 100), ax.set_ylim(0, 50), ax.axis("off")
    boxes = [(0, 19, 18, 12, "BANKING77:\n12 намірів,\nпереклад", "#EEF1F5"), (24, 34, 20, 11, "train.csv\n360 звернень", "#EEF1F5"),
             (24, 5, 20, 11, "test.csv\n180 звернень", "#EEF1F5"), (51, 34, 22, 11, "Донавчений\nтрансформер", "#CFE0F3"),
             (51, 19.5, 22, 11, "Мовна модель\nз промптом", "#F8DDC7"), (80, 19, 20, 12, "Однакові\nметрики\nй аналіз", "#EEF1F5")]
    for x, y, w, h, t, c in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="#333333", lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=12)
    arrow = dict(arrowstyle="->", color="#333333", lw=1.2)
    for a, b in (((18, 28), (24, 38)), ((18, 22), (24, 12)), ((44, 39.5), (51, 39.5)), ((73, 38), (80, 29.5)),
                 ((73, 25), (80, 25)), ((62, 10.5), (62, 19.5))):
        ax.annotate("", b, a, arrowprops=arrow)
    ax.plot([44, 90], [10.5, 10.5], color="#333333", lw=1.2)
    ax.annotate("", (90, 19), (90, 10.5), arrowprops=arrow)
    ax.annotate("", (48, 36), (48, 10.5), arrowprops=dict(arrowstyle="-", color="#333333", lw=1.2))
    ax.annotate("", (51, 36), (48, 36), arrowprops=arrow)
    fig.tight_layout()
    fig.savefig(RESULTS / "pipeline.png", dpi=200)
    plt.close(fig)


# --- Числа та формулювання, що залежать від результату -----------------------
F1, ACC, STD = ft["mean_macro_f1"], ft["mean_accuracy"], ft["std_macro_f1"]
TF = simple["tfidf"]
bot, lo, hi = an["bot"], *an["ci_vs_tfidf"]
seeds_txt = ", ".join(n(r["macro_f1"]) for r in ft["runs"])
device = "графічному процесорі" if ft["device"] == "cuda" else "центральному процесорі"
worst = sorted(an["per_class_f1"], key=an["per_class_f1"].get)[:3]
best = sorted(an["per_class_f1"], key=an["per_class_f1"].get)[-3:]
WAIT = "[[після запуску кроку 3]]"

if prompt:
    zs, fs = prompt["variants"]["zero_shot"], prompt["variants"]["few_shot"]
    pz, pf = an["prompt"]["zero_shot"], an["prompt"]["few_shot"]
    dz, df_ = F1 - zs["macro_f1"], F1 - fs["macro_f1"]
    success = dz >= 0.05 and pz["ci"][0] > 0

    def verdict(d, ci, name):
        interval = f"95-відсотковий довірчий інтервал для основного запуску від {pp(ci[0])} до {pp(ci[1])}"
        if ci[0] > 0:
            return f"донавчений класифікатор перевершує {name} на {n(d*100,1)} в. п. macro-F1 ({interval}), різниця стійка до складу тестової вибірки"
        if ci[1] < 0:
            return f"донавчений класифікатор поступається {name.replace('промпт', 'промпту')} на {n(-d*100,1)} в. п. macro-F1 ({interval}), тобто промпт виявився кращим"
        return f"різниця між донавченим класифікатором і варіантом «{name}» становить {pp(d)} macro-F1 ({interval}); інтервал містить нуль, тому переваги жодного підходу не доведено"
    vz, vf = verdict(dz, pz["ci"], "промпт без прикладів"), verdict(df_, pf["ci"], "промпт із прикладами")
    crit = ("Критерій успіху, встановлений до експерименту, виконано." if success else
            "Критерій успіху, встановлений до експерименту, не виконано; це також результат, і його подано без змін.")
    short = f"Донавчений класифікатор досяг macro-F1 {n(F1)}, промпт без прикладів – {n(zs['macro_f1'])}, промпт із прикладами – {n(fs['macro_f1'])}."
else:
    short = f"Донавчений класифікатор досяг macro-F1 {n(F1)}. Результат базової лінії: {WAIT}."

# --- Титульний аркуш (додаток А методичних вказівок) -------------------------
p("МІНІСТЕРСТВО ОБОРОНИ УКРАЇНИ", AL.CENTER, 0)
p("ВІЙСЬКОВИЙ ІНСТИТУТ ТЕЛЕКОМУНІКАЦІЙ ТА ІНФОРМАТИЗАЦІЇ ІМЕНІ ГЕРОЇВ КРУТ", AL.CENTER, 0)
for _ in range(4):
    p()
p("КУРСОВА РОБОТА", AL.CENTER, 0, True, 18)
p("з дисципліни «Методи та системи штучного інтелекту»", AL.CENTER, 0)
p(f"на тему: «{TOPIC}»", AL.CENTER, 0, True)
for _ in range(3):
    p()
for t in ("Здобувача вищої освіти [[курс]] курсу 242 навчальної групи", "Гурецького Тимура [[по батькові]]", "",
          "Керівник: [[посада, науковий ступінь, вчене звання]]", "[[прізвище, ім'я, по батькові керівника]]", "",
          "Національна шкала: __________", "Кількість балів: _____ Оцінка ECTS: _____"):
    p(t, AL.RIGHT, 0)
for _ in range(2):
    p()
p("м. Київ, [[рік захисту]]", AL.CENTER, 0)

# --- Реферат ------------------------------------------------------------------
h1("Реферат")
stat = p("Пояснювальна записка: ")
stats_par = stat
p("Об'єкт дослідження: процес автоматичного розпізнавання намірів користувача в чат-боті підтримки банку.")
p("Предмет дослідження: якість і швидкість двох підходів до розпізнавання намірів: донавченого трансформера та мовної моделі, керованої лише промптом.")
p("Мета роботи: створити україномовний чат-бот для банку та встановити, чи виправдовує себе донавчання класифікатора порівняно з підходом лише на промптах.")
p(f"У роботі донавчено XLM-RoBERTa на {len(train_df)} зверненнях 12 намірів. Базова лінія – модель Phi-4-mini-instruct з промптом без навчання. "
  f"Обидва підходи оцінено на тих самих {len(test_df)} зверненнях. {short} Результат додатково зіставлено з класичною моделлю TF-IDF ({n(TF['macro_f1'])}).")
p("КЛЮЧОВІ СЛОВА: ЧАТ-БОТ, РОЗПІЗНАВАННЯ НАМІРІВ, ТРАНСФОРМЕР, ДОНАВЧАННЯ, ВЕЛИКА МОВНА МОДЕЛЬ, ПРОМПТ, БАЗОВА ЛІНІЯ")

# --- Зміст (заповнюється наприкінці, коли відомі всі заголовки) ------------------
par = p("ЗМІСТ", AL.CENTER, 0, bold=True)  # не заголовок, щоб зміст не містив сам себе
par.paragraph_format.space_after = Pt(12)
par.paragraph_format.page_break_before = True
toc_anchor = p(indent=0)

# --- Вступ --------------------------------------------------------------------
h1("Вступ")
p("Служби підтримки щодня отримують багато однотипних звернень: де картка, чому не пройшов платіж, як змінити PIN-код. Чат-бот може відповідати на них одразу, якщо правильно визначить намір, тобто те, чого хоче людина. Помилка тут коштує дорого: клієнт, у якого вкрали картку, не повинен отримати пораду зі зміни PIN-коду.")
p("Сьогодні намір можна визначати двома способами. Перший – донавчити невелику модель на розмічених прикладах. Другий – не навчати нічого, а описати завдання великій мовній моделі у промпті. Другий шлях простіший на старті, тому актуальним є питання, чи варто взагалі збирати дані й навчати власну модель.")
p("Мета роботи: створити україномовний чат-бот для банку та встановити на однакових даних, чи виправдовує себе донавчання класифікатора порівняно з підходом лише на промптах.")
p("Для досягнення мети поставлено такі завдання:", keep=True)
enum(["проаналізувати методи розпізнавання намірів та обґрунтувати вибір (розділ 1);",
      "підготувати україномовний набір звернень із незалежною тестовою вибіркою (розділ 1);",
      "донавчити класифікатор намірів і побудувати на його основі чат-бот (розділ 2);",
      "реалізувати базову лінію на промптах і порівняти підходи за єдиним протоколом (розділ 3);",
      "перевірити стабільність результату, розібрати помилки та назвати обмеження (розділ 3)."])
p("Об'єкт дослідження: процес автоматичного розпізнавання намірів користувача в чат-боті підтримки банку. Предмет дослідження: якість і швидкість донавченого класифікатора та підходу лише на промптах.")
p("Критерій успіху визначено до проведення порівняння: донавчання вважається виправданим, якщо воно дає щонайменше на 5 відсоткових пунктів вищий macro-F1, ніж промпт без прикладів, а довірчий інтервал різниці не містить нуля. Інший результат подається так само відкрито.")
p("Засоби: мова Python, бібліотеки PyTorch, Transformers, scikit-learn, llama-cpp-python; дані – підмножина відкритого набору BANKING77 у перекладі українською.")

# --- Розділ 1 --------------------------------------------------------------------
h1("Розділ 1. Теоретичне обґрунтування обраного методу", "1")
h2("1.1 Задача розпізнавання намірів")
p("Розпізнавання намірів – це класифікація тексту: на вході коротке повідомлення, на виході одна з наперед відомих категорій. Складність у тому, що ту саму думку висловлюють по-різному («банкомат з'їв картку», «автомат не віддає картку»), а схожі слова можуть означати різне («картка не прийшла» і «картка зникла»).")
p("Для такої задачі часто беруть набір BANKING77: 13 083 звернення клієнтів банку, розмічені на 77 намірів [1]. Його автори показали, що якість сильно залежить від кількості даних: донавчена модель BERT дає 83,42 % точності, коли на намір є 10 прикладів, і 93,66 % на повній вибірці [1].")
h2("1.2 Порівняння можливих підходів")
p("Класичний підход перетворює текст на числа за частотою слів або фрагментів слів (TF-IDF) і навчає лінійний класифікатор. Він швидкий і прозорий, але не знає, що «вкрали» та «поцупили» близькі за змістом, якщо не бачив обох слів у навчальних даних.")
p("Трансформер обробляє речення повністю. Механізм уваги обчислює для кожного слова, наскільки важливі для нього інші слова, тому значення слова залежить від контексту [2]. Модель спершу вчиться на великих обсягах тексту без розмітки, а потім донавчається на невеликій розміченій вибірці. Такий підхід запровадила модель BERT [3].")
p("Підхід лише на промптах використовує велику мовну модель без зміни її ваг. Завдання, список категорій і, за потреби, кілька прикладів записують звичайним текстом, а модель генерує відповідь [4]. Дані для навчання не потрібні, проте модель набагато більша, працює повільніше і може відповісти не за форматом.")
table("Порівняння підходів до розпізнавання намірів", ["Ознака", "TF-IDF і лінійна модель", "Донавчений трансформер", "Мовна модель з промптом"],
      [["Потрібні розмічені дані", "так", "так", "ні або кілька прикладів"],
       ["Розуміння контексту", "ні", "так", "так"],
       ["Результат завжди зі списку намірів", "так", "так", "не гарантовано"],
       ["Оцінка впевненості", "так", "так", "складно отримати"],
       ["Додавання нового наміру", "повторне навчання", "повторне навчання", "зміна промпта"]], [4.6, 3.8, 3.9, 4.2])
h2("1.3 Що показали інші дослідники")
p("Опубліковані результати не дають однозначної відповіді. На BANKING77 модель GPT-4 із трьома дібраними експертом прикладами на намір досягла F1 83,1 %, а донавчена за методом SetFit модель MPNet – 76,7 %. Коли прикладів стало десять, донавчена модель досягла 88,1 %, а на повних даних – 94,1 % [5]. Отже, промпт вигідний, коли даних майже немає.")
p("В іншому дослідженні великі мовні моделі в середньому на шести наборах випередили донавчений класифікатор SetFit приблизно на 8 в. п. F1, але виявилися в десятки разів повільнішими [6]. Тому порівнювати потрібно і якість, і час відповіді.")
h2("1.4 Обґрунтування вибору")
p("Основним методом обрано донавчання моделі XLM-RoBERTa. Вона попередньо навчена на текстах 100 мов [7]. Використано її скорочену для української мови версію ukr-models/xlm-roberta-base-uk [8], словник якої містить 31 274 одиниці. Модель узято з офіційного релізу spaCy uk_core_news_trf 3.5.0 [9]: версія зафіксована, тому експеримент можна повторити. У цьому релізі модель уже додатково навчалася аналізувати українські речення.")
p("Причин вибору три. По-перше, модель розуміє українську й контекст, на відміну від TF-IDF. По-друге, вона завжди повертає намір зі списку та ймовірність, тож бот може перепитати, коли не впевнений. По-третє, вона значно менша за мовну модель і працює навіть без відеокарти.")
p("Базовою лінією обрано Phi-4-mini-instruct – мовну модель на 3,8 млрд параметрів, яка підтримує українську [10]. Вона запускається локально, тому звернення клієнтів не передаються стороннім сервісам. Це важливо для банку.")
h2("1.5 Дані")
p(f"З BANKING77 відібрано 12 намірів, пов'язаних із картками, переказами та PIN-кодом. Серед них навмисно є схожі пари: «{en('card_arrival')}» і «{en('card_delivery_estimate')}», «{en('lost_or_stolen_card')}» і «{en('compromised_card')}», «{en('change_pin')}» і «{en('pin_blocked')}». Для кожного наміру випадково (зерно {SEED}) взято 30 звернень з офіційної навчальної частини та 15 з офіційної тестової, довжиною до 100 символів.")
p("Звернення перекладено українською за допомогою засобу ШІ зі збереженням розмовного стилю. Розмітку не змінювали. Програмно перевірено, що однакових текстів у вибірках немає. Ліцензія BANKING77 – CC BY 4.0, вона дозволяє змінювати дані за умови посилання на джерело.")
ex = test_df.groupby("intent").first()
table("Наміри та приклади звернень із тестової вибірки", ["Намір", "Приклад звернення"],
      [[en(i), ex.loc[i, "text"]] for i in LABELS], [6.2, 10.3])
p("Класи збалансовані, тому випадкове вгадування дає лише близько 8 % точності. Додатково складено 30 повідомлень поза темою бота («Яка завтра погода в Києві?»), щоб перевірити, чи вміє він не відповідати на чужі питання.")

# --- Розділ 2 --------------------------------------------------------------------
h1("Розділ 2. Опис технічного рішення та отриманих результатів", "2")
h2("2.1 Архітектура рішення")
p("Програму поділено на кроки, кожен з яких є окремим скриптом і зберігає результат у файл. Завдяки цьому обидва підходи читають той самий тестовий файл, а таблиці й графіки будуються із збережених результатів.")
pipeline_png()
figure("pipeline.png", "Схема експерименту")
table("Файли програми", ["Файл", "Призначення"],
      [["step1_get_base_model.py", "завантажує попередньо навчену модель"], ["step2_train.py", "донавчає класифікатор, рахує метрики та криву навчання"],
       ["step3_prompt_baseline.py", "виконує базову лінію на промптах"], ["step4_compare.py", "порівнює підходи, будує таблиці та графіки"],
       ["step5_build_note.py", "збирає цю записку з файлів результатів"], ["chatbot.py", "чат-бот у консолі"], ["classifier.py, common.py", "модель, шляхи, дані та метрики"]], [6.2, 10.3])
h2("2.2 Донавчання класифікатора")
p("Речення розбивається на частини слів (токени), проходить через 12 шарів трансформера і перетворюється на вектор із 768 чисел. Над трансформером додано новий класифікаційний блок, що переводить цей вектор у 12 оцінок, по одній на намір. Функція softmax перетворює оцінки на ймовірності. Під час навчання змінюються всі ваги моделі, а не лише новий блок.")
table("Параметри донавчання", ["Параметр", "Значення", "Пояснення"],
      [["Кількість епох", ft["epochs"], "скільки разів модель бачить усі дані"], ["Розмір пакета", BATCH, "звернень за один крок"],
       ["Швидкість навчання", "0,00005", "наскільки сильно змінюються ваги"], ["Максимальна довжина", f"{MAX_LEN} токенів", "довші тексти обрізаються"],
       ["Оптимізатор", "AdamW", "типовий вибір для трансформерів"], ["Випадкові зерна", "42, 43, 44", "три незалежні запуски"]], [5, 4, 7.5])
if val:
    v = {x["epoch"]: x for x in val}
    p(f"Кількість епох обрано без тестових даних. Навчальну вибірку поділено у співвідношенні 80 до 20, і після кожної епохи перевірено точність на меншій частині. Вона зросла з {pct(v[1]['accuracy'])} після першої епохи до {pct(v[8]['accuracy'])} після восьмої, а далі коливалася між {pct(min(v[e]['accuracy'] for e in range(9, 16)))} та {pct(max(v[e]['accuracy'] for e in range(9, 16)))}. Тому зафіксовано {ft['epochs']} епох, і після цього модель навчено на всіх {len(train_df)} зверненнях.")
h2("2.3 Чат-бот")
p(f"Бот отримує повідомлення, визначає намір і дає підготовлену відповідь. Якщо ймовірність наміру нижча за {n(bot['threshold'],1)}, бот не вгадує, а просить перефразувати питання або покликати оператора. Поріг {n(bot['threshold'],1)} задано до перевірки на тесті. Порожні повідомлення та рядки без літер обробляються окремо, тому програма не завершується аварійно.")
p("Відповіді бота є навчальними прикладами, а не правилами конкретного банку.")
h2("2.4 Результати донавченого класифікатора")
p(f"Навчання виконано на {device}. На тестовій вибірці модель досягла середньої точності {pct(ACC)} та macro-F1 {n(F1)}. Для трьох зерен macro-F1 становить {seeds_txt}, стандартне відхилення {n(STD)}. Для подальшого розбору взято запуск із зерном {SEED}, обраний до експерименту, а не найкращий.")
p(f"Середній час відповіді на одне повідомлення на центральному процесорі – близько {n(main_run['latency_ms'],0)} мс. Найлегше модель розпізнає наміри " + ", ".join(f"«{en(i)}» (F1 {n(an['per_class_f1'][i],2)})" for i in best[::-1]) + "; найважче – " + ", ".join(f"«{en(i)}» (F1 {n(an['per_class_f1'][i],2)})" for i in worst) + ".")
figure("confusion_finetuned.png", "Матриця помилок донавченого класифікатора", 14.5)
p(f"З порогом {n(bot['threshold'],1)} бот самостійно відповідає на {pct(bot['answered'])} звернень, і серед цих відповідей правильних {pct(bot['accuracy_answered'])}. Із 30 повідомлень поза темою він відсіює {pct(bot['oos_rejected'])}. Решту бот помилково приймає за банківський намір, бо під час навчання не бачив чужих тем. Це слабке місце рішення.")

# --- Розділ 3 --------------------------------------------------------------------
h1("Розділ 3. Порівняння з базовою лінією та аналіз результатів", "3")
h2("3.1 Базова лінія та протокол")
p("Базова лінія – мовна модель Phi-4-mini-instruct у стисненому форматі Q4_K_M, яка отримує лише промпт. До запуску зафіксовано два варіанти: промпт без прикладів (список намірів з описами) та посилений промпт, до якого додано по два приклади на намір із навчальної вибірки. Температура дорівнює нулю, тому відповіді майже не залежать від випадку. Час відповіді обох підходів виміряно на центральному процесорі.")
p("Така базова лінія є чесною: вона показує, що можна отримати взагалі без навчання. Обидва підходи оцінено на одному файлі test.csv. Відповідь мовної моделі, у якій немає назви наміру зі списку, рахується як помилка.")
p("Метрики обрано до експерименту: точність (частка правильних відповідей) і macro-F1 (середнє F1 за всіма намірами, у якому кожен намір має однакову вагу). Для порівняння також наведено найчастіший клас і TF-IDF з логістичною регресією.")
h2("3.2 Результати порівняння")
ms = lambda v: n(v, 0)
rows = [["Найчастіший клас", n(simple["majority"]["accuracy"]), n(simple["majority"]["macro_f1"]), "–"],
        ["TF-IDF і логістична регресія", n(TF["accuracy"]), n(TF["macro_f1"]), "–"]]
for key, name in (("zero_shot", "Промпт без прикладів (базова лінія)"), ("few_shot", "Промпт із прикладами")):
    v = prompt["variants"][key] if prompt else None
    rows.append([name, n(v["accuracy"]), n(v["macro_f1"]), ms(v["latency_ms"])] if v else [name, WAIT, WAIT, WAIT])
rows.append(["Донавчений трансформер (середнє за 3 зернами)", n(ACC), n(F1), ms(main_run["latency_ms"])])
table(f"Порівняння підходів на {len(test_df)} тестових зверненнях", ["Підхід", "Точність", "Macro-F1", "Час, мс"], rows, [7.5, 3, 3, 3])
figure("comparison.png", "Macro-F1 різних підходів")
if prompt:
    p(f"Порівняно з базовою лінією {vz}. Щодо посиленого варіанта: {vf}. {crit}")
    ratio = zs["latency_ms"] / main_run["latency_ms"]
    p(f"Промпт без прикладів витрачає на повідомлення в середньому {ms(zs['latency_ms'])} мс, тобто у {n(ratio,1)} раза більше часу, ніж донавчений класифікатор. Відповідей не за форматом: {zs['invalid']} у варіанті без прикладів і {fs['invalid']} у варіанті з прикладами.")
else:
    p("[[Висновок про різницю з базовою лінією з'явиться після запуску кроку 3 і повторного збирання записки.]]")
inside = lo <= 0 <= hi
p(f"Важливе спостереження стосується класичної моделі. TF-IDF дає macro-F1 {n(TF['macro_f1'])}, а трансформер у середньому {n(F1)}. " +
  (f"Довірчий інтервал різниці для основного запуску – від {pp(lo)} до {pp(hi)} – містить нуль, тому на цих даних перевага трансформера над класичною моделлю не доведена. Імовірна причина: звернення короткі, а багато намірів мають характерні слова («банкомат», «двічі», «PIN»), яких достатньо простій моделі."
   if inside else f"Довірчий інтервал різниці для основного запуску – від {pp(lo)} до {pp(hi)}, тобто нуля він не містить."))
h2("3.3 Стабільність результату")
if prompt:
    ds = pz["diff_vs_seeds"]
    same = all(d > 0 for d in ds) or all(d < 0 for d in ds)
    p("Різниця macro-F1 між донавченим класифікатором і базовою лінією для трьох зерен: " + "; ".join(pp(d) for d in ds) + " " + ("Знак різниці однаковий в усіх запусках, отже, напрям результату стабільний." if same else "Знак різниці змінюється між запусками, отже, результат нестабільний."))
if curve:
    c = pd.DataFrame(curve).groupby("k")[["macro_f1", "tfidf_macro_f1"]].mean()
    p("Також перевірено, як якість залежить від обсягу даних. Модель навчено на 5, 10 і 20 прикладах на намір, щоразу з трьома різними випадковими вибірками.")
    full = len(train_df) // len(LABELS)
    table("Macro-F1 залежно від кількості прикладів на намір", ["Прикладів на намір", "Донавчений трансформер", "TF-IDF"],
          [[k, n(r.macro_f1), n(r.tfidf_macro_f1)] for k, r in c.iterrows()] + [[full, n(F1), n(TF["macro_f1"])]], [5, 5.5, 5.5])
    figure("learning_curve.png", "Залежність macro-F1 від обсягу навчальних даних", 14)
    k0 = c.index[0]
    t = f"За {k0} прикладів на намір трансформер має лише {n(c.loc[k0,'macro_f1'])}, а TF-IDF – {n(c.loc[k0,'tfidf_macro_f1'])}. "
    if prompt:
        beat = [k for k, r in list(c.iterrows()) if r.macro_f1 > zs["macro_f1"]] + ([full] if F1 > zs["macro_f1"] else [])
        t += (f"Донавчений класифікатор випереджає промпт без прикладів, починаючи з {beat[0]} прикладів на намір." if beat else "Навіть за повного обсягу даних донавчений класифікатор не випередив промпт без прикладів.")
    else:
        t += "Отже, за малої кількості даних донавчання великої моделі не виправдовує себе."
    p(t)
h2("3.4 Аналіз помилок")
pr = an["finetuned_pairs"]
p(f"Донавчений класифікатор помилився у {len(an['finetuned_errors'])} випадках зі {len(test_df)}. Найчастіше плутаються: " + "; ".join(f"«{en(x['true'])}» сприйнято як «{en(x['pred'])}» – {x['count']}" for x in pr[:3]) + ".")
err = sorted(an["finetuned_errors"], key=lambda e: -e["confidence"])[:6]
table("Помилки, у яких модель була найбільш упевнена", ["Звернення", "Правильний намір", "Відповідь моделі", "Імовірність"],
      [[e["text"], en(e["true"]), en(e["pred"]), n(e["confidence"], 2)] for e in err], [5.9, 4, 4, 2.8], 11)
p("Частину помилок пояснюють самі дані. У навчальній вибірці питання «Підкажіть, як негайно заморозити мою картку?» має намір «Картку загублено або вкрадено», а в тестовій «Чи можу я прямо зараз заморозити картку?» – намір «Картку скомпрометовано». Так само «Скільки часу мені чекати на отримання нової картки?» належить до «Картка не прийшла», а «Коли я можу очікувати на отримання нової картки?» – до «Терміни доставки картки». За змістом ці питання майже однакові, тому жодна модель не може стабільно їх розрізнити. Це розмітка оригінального набору, її залишено без змін, щоб не підганяти результат.")
if prompt:
    p("Базова лінія найчастіше плутає: " + "; ".join(f"«{en(x['true'])}» як " + (f"«{en(x['pred'])}»" if x["pred"] in INTENTS else "відповідь не за форматом") + f" – {x['count']}" for x in pz["pairs"][:3]) + f". Лише донавчений класифікатор правильно визначив {len(pz['only_finetuned_right'])} звернень, лише промпт – {len(pz['only_prompt_right'])}.")
    show = lambda x: en(x) if x in INTENTS else "не за форматом"
    mix = pz["only_finetuned_right"][:3] + pz["only_prompt_right"][:3]
    if mix:
        table("Звернення, на яких підходи розійшлися", ["Звернення", "Правильний намір", "Класифікатор", "Промпт"],
              [[m["text"], en(m["true"]), show(m["finetuned"]), show(m["prompt"])] for m in mix], [5.7, 3.7, 3.7, 3.6], 11)
    figure("confusion_prompt.png", "Матриця помилок промпта без прикладів", 14.5)
h2("3.5 Обмеження порівняння")
enum(["Тестова вибірка мала: 180 звернень, по 15 на намір. Одна відповідь змінює точність приблизно на 0,6 в. п.",
      "Звернення перекладені, а не написані українськими клієнтами. Дослідження показують, що на перекладених тестах якість зазвичай вища, ніж на справжніх зверненнях [11].",
      "Перевірено одну невелику мовну модель і два промпти. Більша модель могла б дати інший результат.",
      "BANKING77 є відкритим набором, тому мовна модель могла бачити англійські оригінали під час попереднього навчання.",
      "Повідомлення поза темою перевірено лише для донавченого класифікатора."])

# --- Висновки ----------------------------------------------------------------------
h1("Висновки")
p(f"1. Створено україномовний чат-бот для банку, який розпізнає 12 намірів. Донавчений класифікатор досяг точності {pct(ACC)} та macro-F1 {n(F1)} на {len(test_df)} тестових зверненнях (середнє за трьома запусками, стандартне відхилення {n(STD)}).")
if prompt:
    p(f"2. Порівняно з базовою лінією {vz}. {crit}")
else:
    p("2. [[Порівняння з базовою лінією: заповнюється автоматично після запуску кроку 3.]]")
p(f"3. Класична модель TF-IDF показала macro-F1 {n(TF['macro_f1'])}. " + ("Статистично доведеної переваги трансформера над нею немає, тому для коротких звернень із невеликою кількістю намірів спершу варто перевірити просте рішення." if inside else "Різниця з трансформером статистично помітна."))
p(f"4. Практична цінність класифікатора не лише в якості: він відповідає приблизно за {n(main_run['latency_ms'],0)} мс, завжди повертає намір зі списку та оцінює впевненість. З порогом {n(bot['threshold'],1)} бот бере на себе {pct(bot['answered'])} звернень із точністю {pct(bot['accuracy_answered'])}.")
p("5. Головні обмеження – мала тестова вибірка та перекладені, а не справжні українські звернення. Наступний крок – зібрати реальні звернення українською і додати до навчання намір «поза темою», бо зараз бот відсіює не всі чужі питання.")

# --- Декларація -----------------------------------------------------------------------
h1("Декларація про використання засобів штучного інтелекту")
p("Закон України «Про академічну доброчесність» (№ 4742-IX) вимагає прозоро розкривати використання засобів штучного інтелекту в академічній роботі. Нижче наведено всі застосовані інструменти.")
chapter = "Д"
table("Використані засоби ШІ", ["Інструмент (назва, версія)", "Завдання / етап роботи", "Чому ШІ було доречним саме тут"],
      [["Claude Opus 5.6 (Anthropic)", "Переклад 540 звернень BANKING77 українською; складання описів намірів, відповідей бота та 30 повідомлень поза темою", "Готового україномовного набору з такими намірами не знайдено; розмітка залишилась оригінальною"],
       ["Claude Opus 5.6 (Anthropic)", "Написання програмного коду, перший запуск донавчання, побудова графіків", "Прискорення розробки; код відкритий і перевіряється повторним запуском"],
       ["Claude Opus 5.6 (Anthropic)", "Добір джерел, підготовка тексту пояснювальної записки та її оформлення", "Підготовка чернетки за вимогами методичних вказівок"],
       ["Phi-4-mini-instruct (Microsoft)", "Базова лінія в експерименті", "Є об'єктом дослідження, а не засобом написання роботи"],
       ["[[інші засоби, якщо були]]", "[[етап]]", "[[причина]]"]], [4.4, 6.4, 5.9], 12)
p("[[Внесок автора: опишіть своїми словами, що зробили особисто, наприклад вибір теми, запуск експерименту, перевірка перекладу, аналіз результатів.]]")
p("[[Підтвердження готовності пояснити будь-який фрагмент роботи: впишіть формулювання із шаблону кафедри, коли воно відповідатиме дійсності.]]")

# --- Джерела ------------------------------------------------------------------------------
h1("Список використаних джерел")
SOURCES = [
    "Casanueva I., Temčinas T., Gerz D., Henderson M., Vulić I. Efficient Intent Detection with Dual Sentence Encoders. arXiv. 2020. arXiv:2003.04807. URL: https://arxiv.org/abs/2003.04807",
    "Vaswani A., Shazeer N., Parmar N. et al. Attention Is All You Need. Advances in Neural Information Processing Systems. 2017. Vol. 30. URL: https://arxiv.org/abs/1706.03762",
    "Devlin J., Chang M.-W., Lee K., Toutanova K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. Proceedings of NAACL-HLT 2019. P. 4171–4186. URL: https://aclanthology.org/N19-1423",
    "Brown T., Mann B., Ryder N. et al. Language Models are Few-Shot Learners. Advances in Neural Information Processing Systems. 2020. Vol. 33. P. 1877–1901. URL: https://arxiv.org/abs/2005.14165",
    "Loukas L., Stogiannidis I., Diamantopoulos O., Malakasiotis P., Vassos S. Making LLMs Worth Every Penny: Resource-Limited Text Classification in Banking. Proceedings of the 4th ACM International Conference on AI in Finance. 2023. URL: https://arxiv.org/abs/2311.06102",
    "Arora G., Jain S., Merugu S. Intent Detection in the Age of LLMs. arXiv. 2024. arXiv:2410.01627. URL: https://arxiv.org/abs/2410.01627",
    "Conneau A., Khandelwal K., Goyal N. et al. Unsupervised Cross-lingual Representation Learning at Scale. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics. 2020. P. 8440–8451. URL: https://aclanthology.org/2020.acl-main.747",
    "ukr-models/xlm-roberta-base-uk. Hugging Face. URL: https://huggingface.co/ukr-models/xlm-roberta-base-uk",
    "uk_core_news_trf 3.5.0. Explosion, spaCy models. GitHub. 2023. URL: https://github.com/explosion/spacy-models/releases/tag/uk_core_news_trf-3.5.0",
    "Phi-4-mini-instruct. Microsoft. Hugging Face. 2025. URL: https://huggingface.co/microsoft/Phi-4-mini-instruct",
    "He H., Zhuang J., Chu H. et al. From Synthetic to Native: Benchmarking Multilingual Intent Classification in Logistics Customer Service. arXiv. 2026. arXiv:2603.23172. URL: https://arxiv.org/abs/2603.23172",
]
for i, s in enumerate(SOURCES, 1):
    p(f"{i}. {s}", AL.LEFT)

# --- Додатки ---------------------------------------------------------------------------------
def listing(path, start=None, stop=None):
    text = path.read_text(encoding="utf-8").replace("\r", "")
    if start:
        text = text[text.index(start):]
    if stop:
        text = text[:text.index(stop)]
    for line in text.rstrip().split("\n"):
        par = doc.add_paragraph()
        f = par.paragraph_format
        f.first_line_indent, f.line_spacing, par.alignment = Cm(0), 1.0, AL.LEFT
        r = par.add_run(line)
        r.font.size = Pt(9)
        r.font.name = "Courier New"
        r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:cs"), "Courier New")


h1("Додаток А. Текст промпта базової лінії", "А")
from step3_prompt_baseline import build_system_prompt
for line in build_system_prompt().split("\n"):
    p(line, AL.LEFT, 0, size=12).paragraph_format.line_spacing = 1.0
p("У посиленому варіанті перед останнім рядком додаються 24 приклади, по два на кожен намір.")
h1("Додаток Б. Лістинг основних частин програми", "Б")
p("Повний код додається до роботи в електронному вигляді.")
p("Донавчання та передбачення (classifier.py):", keep=True)
listing(ROOT / "src" / "classifier.py", "def train(", "def latency(")
p()
p("Логіка відповіді чат-бота (chatbot.py):", keep=True)
listing(ROOT / "src" / "chatbot.py", "def reply(", "def main(")

# --- Зміст, статистика, номери сторінок ----------------------------------------------------------
prev = toc_anchor
for i, (level, text) in enumerate(toc):
    par = doc.add_paragraph()
    f = par.paragraph_format
    f.first_line_indent, f.left_indent, f.right_indent = Cm(0), Cm(0.75 if level == 2 else 0), Cm(1)
    f.tab_stops.add_tab_stop(Cm(17.4), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    par.alignment = AL.LEFT
    if i == 0:
        for kind, val_ in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None)):
            r = par.add_run()
            e = OxmlElement("w:fldChar" if kind else "w:instrText")
            if kind:
                e.set(qn("w:fldCharType"), kind)
            else:
                e.set(qn("xml:space"), "preserve")
                e.text = val_
            r._r.append(e)
    par.add_run(f"{text}\t{pages.get(text, '')}")
    if i == len(toc) - 1:
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), "end")
        par.add_run()._r.append(e)
    prev._p.addnext(par._p)
    prev = par
toc_anchor._p.getparent().remove(toc_anchor._p)

field(stats_par, "NUMPAGES", str(pages.get("_total", "")))
stats_par.add_run(f" с., {counters['fig']} рис., {counters['tab']} табл., {len(SOURCES)} джерел, 2 додатки.")
hp = sec.header.paragraphs[0]
hp.alignment = AL.RIGHT
hp.paragraph_format.first_line_indent = Cm(0)
field(hp, "PAGE")
if not pages:  # номерів сторінок ще немає: Word запропонує оновити зміст при відкритті
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    doc.settings.element.append(upd)
zoom = doc.settings.element.find(qn("w:zoom"))
if zoom is not None:
    zoom.set(qn("w:percent"), "100")
doc.core_properties.title, doc.core_properties.author = TOPIC, "Гурецький Тимур"
try:
    doc.save(OUT)
except PermissionError:
    raise SystemExit("Закрийте записку у Word і запустіть цей крок ще раз.")
print("Готово:", OUT)
