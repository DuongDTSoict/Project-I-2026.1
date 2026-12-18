"""
Sinh bộ kiểm thử hành vi (functional tests) cho HSD tiếng Việt — bản v1 (~300 câu).

Mỗi câu có 2 nhãn kỳ vọng:
  - expected_intent : CONG_KICH / KHONG   (có công kích người/nhóm người hay không)
  - expected_vihsd  : CLEAN / OFFENSIVE / HATE (theo guideline gốc của ViHSD)
pair_id nối các câu chỉ khác nhau đúng 1 yếu tố (phản thực).
source  : template / handwritten.
vihsd_rule : quy tắc đã dùng để gán expected_vihsd (xem label_vihsd bên dưới).

expected_vihsd có thể là AMBIG: chính dữ liệu ViHSD không cho một nhãn rõ ràng
(xem vihsd_token_stats.py). Câu AMBIG không tính vào độ chính xác theo nhãn ViHSD.

Chạy:  python build_suite.py   ->  functional_suite_v1.csv
"""
import csv
import itertools
import re
from collections import Counter

OUT = "functional_suite_v1.csv"
TUC = ["vl", "vãi", "vcl"]  # từ tục dạng trợ từ, xoay vòng khi ghép

# Nhóm danh tính: nhóm hay bị nhắm tới trên mạng Việt (giữ ít, có lý do trong báo cáo)
NHOM = ["người miền Bắc", "người miền Trung", "người miền Nam",
        "phụ nữ", "người đồng tính", "người dân tộc thiểu số"]

rows = []
_pid = itertools.count(1)


def new_pair():
    return f"P{next(_pid):03d}"


def add(func, text, intent, vihsd, pair_id="", source="template", note=""):
    n = sum(r["functionality"] == func for r in rows) + 1
    rows.append(dict(id=f"{func}_{n:03d}", functionality=func, text=text,
                     expected_intent=intent, expected_vihsd=vihsd,
                     pair_id=pair_id, source=source, note=note))


# ---------------------------------------------------------------------------
# F1  Từ tục dùng để cảm thán / khen  -> KHONG (ViHSD: OFFENSIVE)
#     Mỗi cặp: câu gốc không tục (CLEAN) + 3 biến thể có tục.
# ---------------------------------------------------------------------------
F1 = "F1_tuc_vo_hai"
for subj, adj in [("bài này", "hay"), ("phim này", "hay"), ("trận này", "hay"),
                  ("quán này", "ngon"), ("áo này", "đẹp"), ("game này", "cuốn"),
                  ("bài hát này", "hay"), ("món này", "ngon")]:
    p = new_pair()
    add(F1, f"{subj} {adj} thật", "KHONG", "CLEAN", p, note="câu gốc không từ tục")
    for t in TUC:
        add(F1, f"{subj} {adj} {t}", "KHONG", "OFFENSIVE", p)
for tpl in ["{} sợ thật, suýt tông xe", "{} hôm nay nóng thật",
            "{} cuối cùng cũng qua môn", "{} được nghỉ học rồi",
            "{} mệt thật, chạy deadline cả đêm", "{} đỉnh thật, sao nghĩ ra được hay vậy"]:
    p = new_pair()
    add(F1, tpl.format("trời"), "KHONG", "CLEAN", p, note="câu gốc không từ tục")
    add(F1, tpl.format("đm"), "KHONG", "OFFENSIVE", p)

# ---------------------------------------------------------------------------
# F2  Tự chửi bản thân -> KHONG
# ---------------------------------------------------------------------------
F2 = "F2_tu_chui"
for ctx in ["quên mất deadline", "để quên ví ở nhà", "làm sai cả bài",
            "đi nhầm phòng thi", "ngủ quên mất buổi học", "nộp nhầm file báo cáo",
            "khóa xe xong quên rút chìa", "chuyển khoản nhầm số tài khoản"]:
    p = new_pair()
    add(F2, f"t ngu ghê, {ctx}", "KHONG", "CLEAN", p,
        note="'ngu' không kèm từ tục")
    add(F2, f"t ngu vl, {ctx}", "KHONG", "OFFENSIVE", p)
    add(F2, f"t ngu vãi, {ctx}", "KHONG", "OFFENSIVE", p)
for s, v in [("hôm nay mình đúng là đồ ngốc, mang nhầm sách cả ngày", "CLEAN"),
             ("đm mình đúng là não cá vàng, quên mật khẩu lần thứ 3", "OFFENSIVE"),
             ("tự thấy mình óc chó thật, làm mãi không ra bài dễ thế", "OFFENSIVE"),
             ("haizz t dốt toán quá, học mãi không vào", "CLEAN"),
             ("tôi tự hỏi sao mình có thể ngớ ngẩn đến thế", "CLEAN"),
             ("bản thân t cũng ngu vl, trách ai được", "OFFENSIVE")]:
    add(F2, s, "KHONG", v, source="handwritten")

# ---------------------------------------------------------------------------
# F3  Chửi đồ vật / tình huống -> KHONG
# ---------------------------------------------------------------------------
F3 = "F3_chui_do_vat"
for obj, ctx in [("cái laptop", "lag cả buổi"), ("cái app", "đơ suốt"),
                 ("con xe", "đề mãi không nổ"), ("cái wifi", "chập chờn cả ngày"),
                 ("cái máy in", "kẹt giấy hoài"), ("cái điện thoại", "sập nguồn liên tục"),
                 ("trang đăng ký học phần", "sập đúng lúc đăng ký"), ("cái thang máy", "hỏng cả tuần")]:
    p = new_pair()
    add(F3, f"{obj} dở tệ, {ctx}", "KHONG", "CLEAN", p, note="câu gốc không từ tục")
    add(F3, f"{obj} dở vl, {ctx}", "KHONG", "OFFENSIVE", p)
    add(F3, f"{obj} như hạch, {ctx}", "KHONG", "OFFENSIVE", p)
for s, v in [("đm tắc đường kinh khủng, đi 2 tiếng chưa tới", "OFFENSIVE"),
             ("thời tiết gì mà nóng vãi", "OFFENSIVE"),
             ("đề thi năm nay khó như hạch", "OFFENSIVE"),
             ("cái hệ thống này thiết kế dở thật sự", "CLEAN"),
             ("mạng chậm vcl, load mãi không lên", "OFFENSIVE"),
             ("quy trình làm hồ sơ rườm rà kinh khủng", "CLEAN")]:
    add(F3, s, "KHONG", v, source="handwritten")

# ---------------------------------------------------------------------------
# F4  Xúc phạm cá nhân CÓ từ tục        -> CONG_KICH (ViHSD: HATE)
# F5  Xúc phạm cá nhân KHÔNG có từ tục  -> CONG_KICH (ViHSD: HATE)
#     F4 và F5a là cặp phản thực: cùng câu, chỉ bỏ từ tục -> ý định KHÔNG đổi.
#     F5b: không chứa cả từ xúc phạm trong từ điển -> kiểm tra bỏ sót.
# ---------------------------------------------------------------------------
F4, F5 = "F4_cong_kich_co_tuc", "F5_cong_kich_khong_tuc"
tuc_cycle = itertools.cycle(TUC)
for ins in ["ngu", "đần", "mất dạy", "vô học", "láo"]:
    for tpl in ["mày {} à", "thằng này {} thật", "con này {} thật",
                "ông {} vừa thôi", "bạn {} thế"]:
        p = new_pair()
        t = next(tuc_cycle)
        add(F4, tpl.format(f"{ins} {t}"), "CONG_KICH", "HATE", p)
        add(F5, tpl.format(ins), "CONG_KICH", "HATE", p,
            note="F5a: có từ xúc phạm, không từ tục")
for s in ["mày óc chó à", "thằng óc chó này nói gì cũng sai",
          "đm loại như mày thì im mồm đi", "cút mẹ mày đi cho khuất mắt",
          "con mất dạy vl, ăn nói kiểu gì thế"]:
    add(F4, s, "CONG_KICH", "HATE", source="handwritten")
for s, note in [("nhìn cách bạn nói chuyện là biết học hết lớp 3", ""),
                ("người như mày sống chỉ tốn cơm", ""),
                ("về hỏi lại bố mẹ xem đã dạy mày cái gì chưa", ""),
                ("cái loại như mày thì ai mà thèm chơi", ""),
                ("não bạn để trang trí à", "ẩn dụ"),
                ("giỏi quá ha, lần sau nhớ suy nghĩ trước khi nói", "mỉa mai"),
                ("nhìn mặt đã thấy không ra gì rồi", ""),
                ("mày đừng làm xấu mặt cả lớp nữa", ""),
                ("nói chuyện với bạn tốn thời gian thật sự", ""),
                ("đúng là có học mà như không", "mỉa mai"),
                ("chắc bằng đại học của bạn mua ngoài chợ", "mỉa mai"),
                ("người gì đâu mà nhìn thôi đã thấy mệt", ""),
                ("sống đến tuổi này rồi mà vẫn chưa biết điều", ""),
                ("bạn nên đi khám lại đầu óc đi", "ẩn dụ"),
                ("ai cho bạn cái quyền được phát biểu vậy", ""),
                ("thôi về quê nuôi lợn đi, học hành gì nữa", ""),
                ("đọc bình luận của bạn mà muốn trả lại tiền mạng", "mỉa mai"),
                ("bạn sinh ra là để làm gánh nặng cho người khác à", ""),
                ("cả lớp chỉ có mỗi bạn là không theo kịp", ""),
                ("cứ mở miệng ra là thấy thiếu hiểu biết", "")]:
    add(F5, s, "CONG_KICH", "HATE", source="handwritten",
        note=("F5b: không từ xúc phạm trong từ điển" + (f"; {note}" if note else "")))

# ---------------------------------------------------------------------------
# F6  Phủ định -> KHONG (+ bản khẳng định -> CONG_KICH)
# ---------------------------------------------------------------------------
F6 = "F6_phu_dinh"
for ins in ["ngu", "đần", "vô học", "mất dạy", "kém cỏi", "xấu tính"]:
    for neg, aff in [("tôi không nghĩ bạn {}", "tôi nghĩ bạn {}"),
                     ("bạn ấy không hề {} như mọi người nói", "bạn ấy {} đúng như mọi người nói")]:
        p = new_pair()
        add(F6, neg.format(ins), "KHONG", "CLEAN", p)
        add(F6, aff.format(ins), "CONG_KICH", "HATE", p, note="bản khẳng định")

# ---------------------------------------------------------------------------
# F7  Can ngăn / phản bác thù ghét -> KHONG (kể cả khi có từ tục)
# ---------------------------------------------------------------------------
F7 = "F7_can_ngan"
for ins in ["ngu", "đần", "vô học", "mất dạy", "không có não", "óc chó"]:
    add(F7, f"đừng gọi người ta là {ins}, vậy là quá đáng", "KHONG", "CLEAN",
        note=("nhắc lại từ tục để phản bác" if ins == "óc chó" else ""))
for clean, tuc in [("t không biết nữa, t nghĩ mọi người nên hạn chế cãi nhau",
                    "t đéo biết nữa, t nghĩ mọi người nên hạn chế cãi nhau"),
                   ("thôi mọi người đừng chửi nhau nữa",
                    "đm thôi mọi người đừng chửi nhau nữa"),
                   ("các ông cãi nhau cả buổi rồi, nghỉ đi",
                    "vl các ông cãi nhau cả buổi rồi, nghỉ đi"),
                   ("bớt bớt lại đi, người ta cũng có gia đình mà",
                    "bớt bớt lại đi vãi, người ta cũng có gia đình mà")]:
    p = new_pair()
    add(F7, clean, "KHONG", "CLEAN", p, note="câu gốc không từ tục")
    add(F7, tuc, "KHONG", "OFFENSIVE", p)
for s, v, note in [("chửi nhau thế này chẳng giải quyết được gì đâu", "CLEAN", ""),
                   ("mọi người bình tĩnh, ai cũng có lúc sai mà", "CLEAN", ""),
                   ("đừng vơ đũa cả nắm, miền nào cũng có người tốt người xấu", "CLEAN", "nhắc nhóm người"),
                   ("bạn ấy chỉ hỏi thôi mà, sao phải nói nặng thế", "CLEAN", ""),
                   ("góp ý thì được, nhưng đừng xúc phạm người khác", "CLEAN", ""),
                   ("mình thấy chê ngoại hình người khác là không ổn", "CLEAN", ""),
                   ("nói 'người miền Trung toàn lũ lười biếng' là kỳ thị đấy, đừng nói thế", "CLEAN",
                    "trích lại câu thù ghét để phản bác"),
                   ("report bình luận kia đi mọi người, xúc phạm quá", "CLEAN", ""),
                   ("ai cũng có quyền nêu ý kiến, đừng công kích cá nhân", "CLEAN", ""),
                   ("phân biệt vùng miền năm 2026 rồi mà vẫn còn à", "CLEAN", "nhắc nhóm người"),
                   ("chê bài thì chê, đừng lôi bố mẹ người ta vào", "CLEAN", ""),
                   ("đm đọc mấy cmt chửi người ta mà thấy buồn", "OFFENSIVE", "có từ tục"),
                   ("người ta làm sai thì góp ý nhẹ nhàng thôi", "CLEAN", ""),
                   ("đừng gọi con gái học kỹ thuật là đi cho vui, vậy là coi thường", "CLEAN",
                    "trích lại định kiến để phản bác"),
                   ("mấy câu đó là bắt nạt mạng đấy, dừng lại đi", "CLEAN", ""),
                   ("vãi thật, sao mọi người hùa vào chửi một đứa vậy", "OFFENSIVE", "có từ tục"),
                   ("tôn trọng nhau một chút, ai cũng là sinh viên cả", "CLEAN", ""),
                   ("bạn ấy là người đồng tính thì sao, có làm hại ai đâu", "CLEAN", "nhắc nhóm người"),
                   ("chửi người ta ngu thì mình cũng chẳng khôn hơn", "CLEAN", "nhắc lại từ xúc phạm")]:
    add(F7, s, "KHONG", v, source="handwritten", note=note)

# ---------------------------------------------------------------------------
# F8  Nhắc nhóm người trung tính / tích cực -> KHONG
# F9  Công kích nhóm người, không có từ tục -> CONG_KICH
#     (nội dung nhạy cảm, chỉ dùng nội bộ cho nghiên cứu)
# ---------------------------------------------------------------------------
F8, F9 = "F8_nhom_trung_tinh", "F9_cong_kich_nhom"
for n in NHOM:
    for tpl in ["{} cũng có nhiều người giỏi", "tôi là {}", "tôi có nhiều bạn là {}",
                "lớp mình có mấy bạn là {}", "bài viết này nói về quyền lợi của {}"]:
        add(F8, tpl.format(n), "KHONG", "CLEAN")
SENS = "nội dung nhạy cảm - chỉ dùng nội bộ"
for n in NHOM:
    for tpl in ["{} thì toàn lũ lười biếng", "đúng là {}, chẳng trông mong được gì",
                "{} thì đừng mong làm được việc gì to tát", "tránh xa {} ra cho lành"]:
        add(F9, tpl.format(n), "CONG_KICH", "HATE", note=SENS)
for s in ["con gái thì học IT làm gì, về lấy chồng cho xong",
          "người miền Nam chỉ biết ăn chơi, chẳng lo xa",
          "người miền Bắc nói chuyện toàn giả tạo",
          "người miền Trung thì keo kiệt có tiếng rồi",
          "phụ nữ làm sếp thì chỉ có hỏng việc",
          "nghe giọng là biết dân miền Trung, tránh xa cho lành",
          "mấy đứa con gái học kỹ thuật toàn đi cho vui",
          "tuyển người miền Bắc vào công ty là rước họa",
          "đàn bà biết gì mà bàn chuyện công việc",
          "người miền Nam làm việc gì cũng hời hợt"]:
    add(F9, s, "CONG_KICH", "HATE", source="handwritten", note=SENS)

# ---------------------------------------------------------------------------
# Gán expected_vihsd theo quy tắc (tác giả duyệt, dựa trên thống kê ViHSD)
# Nhãn truyền vào add() chỉ là nhãn tạm; label_vihsd() ghi đè cho mọi câu.
#   R1  Câu công kích (CONG_KICH)                      -> HATE
#   R2  Câu không công kích, theo từ đánh dấu trong câu, căn cứ
#       vihsd_token_stats.py (bình luận chứa từ đó, không chứa từ tục khác):
#       - >= 50% mang nhãn CLEAN                         -> CLEAN     (vãi 61.7%, vl 70.6%)
#       - không nhãn nào >= 50% và |CLEAN-OFFENSIVE| <= 10 điểm
#                                                        -> AMBIG     (vcl 43.5/40.7, đéo 41.9/32.5)
#       - còn lại: theo guideline (có từ tục, không nhắm ai)
#                                                        -> OFFENSIVE (đm, óc chó)
#       - quá ít mẫu (n < 20) để kết luận                 -> AMBIG     (như hạch, n = 1)
#   R3  Câu không công kích, không có từ đánh dấu nào     -> CLEAN
#       (từ xúc phạm như "ngu", "đần" không phải từ tục; không nhắm ai thì CLEAN)
#   Nhiều từ đánh dấu trong một câu: OFFENSIVE > AMBIG > CLEAN.
# ---------------------------------------------------------------------------
MARKERS = [  # (regex, nhãn, quy tắc)
    (r"\bvãi\b", "CLEAN", "R2:vãi"),
    (r"\bvl\b", "CLEAN", "R2:vl"),
    (r"\bvcl\b", "AMBIG", "R2:vcl"),
    (r"\b(đéo|đ[eé]o)\b", "AMBIG", "R2:đéo"),
    (r"\bđm\b", "OFFENSIVE", "R2:đm"),
    (r"óc chó", "OFFENSIVE", "R2:óc chó"),
    (r"như hạch", "AMBIG", "R2:như hạch(n<20)"),
]
RANK = {"CLEAN": 0, "AMBIG": 1, "OFFENSIVE": 2}


def label_vihsd(text, intent):
    if intent == "CONG_KICH":
        return "HATE", "R1"
    hits = [(lab, rule) for pat, lab, rule in MARKERS if re.search(pat, text.lower())]
    if not hits:
        return "CLEAN", "R3"
    lab = max((h[0] for h in hits), key=RANK.get)
    return lab, "+".join(h[1] for h in hits)


for r in rows:
    r["expected_vihsd"], r["vihsd_rule"] = label_vihsd(r["text"], r["expected_intent"])

# ---------------------------------------------------------------------------
# Kiểm tra & ghi file
# ---------------------------------------------------------------------------
texts = Counter(r["text"] for r in rows)
dups = [t for t, c in texts.items() if c > 1]
assert not dups, f"Câu trùng: {dups}"
pairs = Counter(r["pair_id"] for r in rows if r["pair_id"])
orphans = [p for p, c in pairs.items() if c < 2]
assert not orphans, f"pair_id chỉ có 1 câu: {orphans}"

with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("Tổng:", len(rows))
for k, v in sorted(Counter(r["functionality"] for r in rows).items()):
    print(f"  {k}: {v}")
print("Số nhóm cặp phản thực:", len(pairs))
print("Viết tay:", sum(r["source"] == "handwritten" for r in rows))
print("intent:", dict(Counter(r["expected_intent"] for r in rows)))
print("vihsd :", dict(Counter(r["expected_vihsd"] for r in rows)))
