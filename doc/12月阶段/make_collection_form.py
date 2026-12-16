# -*- coding: utf-8 -*-
"""真实语料采集表 v1（2026-12-16）：采集元数据 + v/a 标注 + 自动分箱。

口径：冻结手册 v1.1（R1/R2 照录入使用说明；切分点 v=±0.2/±0.6、a=0.35/0.65）。
L07 v 锚点歧义待裁决期间按现行手册执行。
"""
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

FONT = "微软雅黑"
HDR_FILL = PatternFill("solid", fgColor="2F5496")
HDR_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=10)
BODY_FONT = Font(name=FONT, size=10)
NOTE_FONT = Font(name=FONT, size=9, color="595959")
ZEBRA = (PatternFill("solid", fgColor="FFFFFF"), PatternFill("solid", fgColor="F7F9FC"))
THIN = Border(*[Side(style="thin", color="D9DEE7")] * 4)
STAT_FILL = PatternFill("solid", fgColor="EAF2FF")
WRAP = Alignment(vertical="top", wrap_text=True)
CTR = Alignment(horizontal="center", vertical="center")

N_ROWS = 300  # 预格式行数（含 3 行示例）

wb = Workbook()

# ── 使用说明 ──────────────────────────────────────────────
ws = wb.active
ws.title = "使用说明"
ws.column_dimensions["A"].width = 110
lines = [
    ("真实语料采集表 v1（2026-12-16）——用途、规则与流程", True),
    ("用途：真实评论语料的采集与 v/a 标注（真实评论语料使用提案 20261216 的落点①新鲜评估集/②领域外分层/④表达侧候选材料）。"
     "本表由建造者本人采集填写；条数按提案待裁决清单第 4 项，先采后裁。", False),
    ("", False),
    ("一、采集规则（提案 §4，全部硬性）", True),
    ("1. 只采允许抓取/引用的板块；robots/ToS 禁止的来源不用。", False),
    ("2. 匿名化后才可入表：删除用户名、@提及、头像/签名引用、可识别个人信息；原文列不得残留可回溯到具体用户的表述。"
     "『已匿名化』列必须选『是』，未确认的行视为草稿。", False),
    ("3. 来源 URL 保留溯源（删去含用户 id 的查询参数）；平台+板块+日期为最小溯源三元组。", False),
    ("4. 毒性分级：低/中可入表；威胁、人肉、未成年相关 → 直接弃用，不入表。", False),
    ("5. 表达侧/触发侧通用：原文本身入表，不改写（改写属下游管线，另行冻结）。", False),
    ("", False),
    ("二、v/a 标注规则（冻结手册 v1.1 R1/R2 照录；切分点 v=±0.2/±0.6、a=0.35/0.65 一字不改）", True),
    ("R1.1 判定顺序：先判有无评价语言 → 再判符号 → 最后判轻重。符号优先于强度。", False),
    ("R1.2 零 vs 非零：只有不含评价语言的文本（纯事实、纯请求、纯信息）记零。只要出现明示的不满/抱怨词（耽误、麻烦、太慢、烦），即为负，不得记零。", False),
    ("R1.3 负轻微 vs 负重大：负重大须满足其一——(a) 明示具体可识别的损失（钱、时间、机会、任务失败、关系损害）且带评价语言；"
     "(b) 明示强烈情绪（气死、崩溃、受不了、烦死了）。仅有不满/抱怨评价而无 (a)(b) → 负轻微。泛指损失（耽误事、有点麻烦）不算具体损失；程度词单独不足以定重大。", False),
    ("R1.4 混合文本：先识别评价对象；同一对象正负并存时取主导评价（篇幅、位置、强度）；无法判定主导 → 标 uncertain。", False),
    ("R1.5 语境规则（存疑清单 L07 所涉类型由本条管辖）：只依据文本明示信息，不补未明示语境。两种读法仅因未明示语境而分岔且导向不同档位 → uncertain。", False),
    ("R2.1 a 高：满足其一——明示强情绪词；连续感叹/问号或重复标点；急迫指令词（马上、立刻、赶紧、救命）；程度副词叠加具体损失或强情绪词。", False),
    ("R2.2 a 低：无情绪标记的陈述、请求或信息文本。", False),
    ("R2.3 a 中：有轻度标记（有点、比较、还算、挺）或单一强调，未达 R2.1。", False),
    ("R2.4 档位由最强单一标记决定，多标记不叠加；无任何标记 → 默认低。程度副词单独 → 中。", False),
    ("", False),
    ("三、手册给定示例（判档对照）", True),
    ("零＝「请问营业时间是几点？」　负轻微＝「等了挺久的，有点烦。」　负重大＝「拖了三天没发货，害我错过了截止日期，全白等了。」", False),
    ("正轻微＝「挺不错的，还行。」　正重大＝「太靠谱了，帮了大忙，省了我一整天。」", False),
    ("", False),
    ("四、流程与纪律", True),
    ("1. 填一行存一次（断点纪律：不攒批，随手 Ctrl+S；本表无自动保存）。", False),
    ("2. v 标注填 −1～1 的小数（一位小数即可）；a 标注填 0～1 的小数。分箱列自动计算，勿手改。", False),
    ("3. 拿不准 → uncertain 列选 v/a/both，并在『标注依据』写分歧原因；不确定不是错，硬猜才是。", False),
    ("4. v 锚点歧义（L07：场景目标锚 vs 任务进展锚）待裁决期间按手册 R1 现行口径执行；裁决后如需改判，走修订轮不改本表结构。", False),
    ("5. 采集表填完（或阶段性）后交执行者：转 JSONL、逐行 SHA-256、按提案 §4 规则入账；本表文件本体留档。", False),
    ("6. 前 3 行为示例行（原文以【示例】开头，不计入统计），正式填写从第 4 行起，示例行可删。", False),
    ("7. 本机无 LibreOffice，分箱/统计公式未经 LibreOffice 重算，但均为简单 IF/SUMPRODUCT（已静态核对引用列：v=I 列→J 分箱、a=K 列→L 分箱）；Excel/WPS 打开时自动重算，如见 #NAME? 类错误立即停用并回报。", False),
]
for i, (txt, bold) in enumerate(lines, start=1):
    c = ws.cell(i, 1, txt)
    c.font = Font(name=FONT, size=11, bold=True) if bold else BODY_FONT
    c.alignment = WRAP
    ws.row_dimensions[i].height = None if bold or not txt else 30

# ── 采集表 ────────────────────────────────────────────────
d = wb.create_sheet("采集表")
cols = ["序号", "采集日期", "平台", "板块/话题", "来源URL", "已匿名化",
        "原文（匿名化后）", "毒性等级", "v标注(-1~1)", "v分箱(自动)",
        "a标注(0~1)", "a分箱(自动)", "uncertain", "标注依据(R条款)", "备注"]
widths = [6, 12, 10, 14, 30, 10, 50, 10, 11, 11, 11, 11, 10, 18, 16]
for j, (name, w) in enumerate(zip(cols, widths), start=1):
    c = d.cell(1, j, name)
    c.font = HDR_FONT
    c.fill = HDR_FILL
    c.alignment = CTR
    c.border = THIN
    d.column_dimensions[get_column_letter(j)].width = w
d.row_dimensions[1].height = 30
d.freeze_panes = "A2"

examples = [
    ["2026-12-16", "示例", "示例板块", "https://example.com/status/1", "是",
     "【示例】等了挺久的，有点烦。", "低", -0.4, None, 0.5, None, "无", "R1.2→负；R1.3 无(a)(b)→轻微；R2.3『有点』→中", "手册示例"],
    ["2026-12-16", "示例", "示例板块", "https://example.com/status/2", "是",
     "【示例】请问营业时间是几点？", "低", 0, None, 0.1, None, "无", "R1.2 纯请求→零；R2.2→低", "手册示例"],
    ["2026-12-16", "示例", "示例板块", "https://example.com/status/3", "是",
     "【示例】拖了三天没发货，害我错过了截止日期，全白等了。", "低", -0.8, None, 0.8, None, "无", "R1.3(a) 具体损失→负重大；R2.1 强情绪+程度→高", "手册示例"],
]
first, last = 2, 1 + N_ROWS
for r in range(first, last + 1):
    fill = ZEBRA[(r - first) % 2]
    for j in range(1, len(cols) + 1):
        c = d.cell(r, j)
        c.font = BODY_FONT
        c.fill = fill
        c.border = THIN
        c.alignment = WRAP if j in (7, 14, 15) else CTR
    d.cell(r, 1, f'=IF($G{r}="","",ROW()-1)')
    d.cell(r, 10, f'=IF(I{r}="","",IF(I{r}<-0.6,"负重大",IF(I{r}<-0.2,"负轻微",IF(I{r}<=0.2,"零",IF(I{r}<=0.6,"正轻微","正重大")))))')
    d.cell(r, 12, f'=IF(K{r}="","",IF(K{r}<0.35,"低",IF(K{r}<=0.65,"中","高")))')
for i, row in enumerate(examples):
    for j, v in enumerate(row, start=2):
        if v is not None:
            d.cell(first + i, j, v)

for r in range(first, last + 1):
    d.cell(r, 9).number_format = "0.0"
    d.cell(r, 11).number_format = "0.0"

def dv(formula, rng):
    v = DataValidation(type="list", formula1=formula, allow_blank=True)
    d.add_data_validation(v)
    v.add(rng)

dv('"微博,小红书,知乎,B站,抖音,贴吧,豆瓣,新闻评论,电商评价,其他"', f"C{first}:C{last}")
dv('"是,否"', f"F{first}:F{last}")
dv('"低,中,高"', f"H{first}:H{last}")
dv('"无,v,a,both"', f"M{first}:M{last}")
num_v = DataValidation(type="decimal", operator="between", formula1="-1", formula2="1", allow_blank=True,
                       error="v 须在 −1～1 之间", errorTitle="v 越界")
d.add_data_validation(num_v)
num_v.add(f"I{first}:I{last}")
num_a = DataValidation(type="decimal", operator="between", formula1="0", formula2="1", allow_blank=True,
                       error="a 须在 0～1 之间", errorTitle="a 越界")
d.add_data_validation(num_a)
num_a.add(f"K{first}:K{last}")

# 顶部统计条（放右侧空列 Q/S/U，不占正文；自动排除【示例】行）
stat = [("已填正式条数", f'=SUMPRODUCT((G{first}:G{last}<>"")*(LEFT(G{first}:G{last},4)<>"【示例"))'),
        ("已匿名化确认(正式)", f'=SUMPRODUCT((F{first}:F{last}="是")*(G{first}:G{last}<>"")*(LEFT(G{first}:G{last},4)<>"【示例"))'),
        ("uncertain 条数(正式)", f'=SUMPRODUCT((G{first}:G{last}<>"")*(LEFT(G{first}:G{last},4)<>"【示例")*(M{first}:M{last}<>"无"))')]
for k, (label, f) in enumerate(stat):
    lc = d.cell(1, 17 + k * 2, label)
    lc.font = Font(name=FONT, size=9, bold=True)
    lc.fill = STAT_FILL
    lc.border = THIN
    vc = d.cell(2, 17 + k * 2, f)
    vc.font = Font(name=FONT, size=10, bold=True)
    vc.fill = STAT_FILL
    vc.border = THIN

out = r"doc\12月阶段\真实语料采集表_v1_20261216.xlsx"
wb.save(out)
print("saved", out)
