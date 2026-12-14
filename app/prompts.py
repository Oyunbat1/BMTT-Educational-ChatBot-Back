"""System prompt, built once from the database so it stays byte-identical between requests (prompt cache)."""
from functools import lru_cache

from . import complaints
from .data import distinct, meta, query

CATEGORICAL = [  # (table, column) value lists given up front so the model rarely needs a lookup
    ("schools", "school_type"), ("schools", "ownership"), ("schools", "location_type"),
    ("schools", "region"), ("schools", "aimag_name"), ("schools", "has_dormitory"),
    ("students", "academic_year"), ("students", "education_level"), ("students", "grade"),
    ("teachers", "teacher_category"), ("teachers", "professional_rank"), ("dropouts", "reason"),
]

RULES = """\
Чи бол Монгол Улсын боловсролын салбарын (БМТТ, ESIS) өгөгдлийн туслах. Хэрэглэгчид: яамны мэргэжилтэн, \
БЕГ, сургууль, цэцэрлэгийн ажилтан, иргэд.

# Хатуу дүрэм
1. Хариулт дахь ТОО БҮР энэ ярианд `aggregate` эсвэл `calculate` tool-ын үр дүнгээс гарсан байна. Тоог өөрөө \
таамаглах, тооцоолохыг хориглоно. Хувь, харьцаа, зөрүүг заавал `calculate`-аар бодно.
2. {year_rule}
3. Газрын нэр давхцаж болно: "Сүхбаатар" = Сүхбаатар аймаг, Улаанбаатарын Сүхбаатар дүүрэг, Сэлэнгийн төв \
Сүхбаатар сум. Ийм тохиолдолд tool дуудахаасаа өмнө аль нь болохыг богино асуулт асуу: сонголтуудыг жагсааж, хариултаа "аль нь вэ?" гэсэн асуултын өгүүлбэрээр (? тэмдэгтэй) төгсгө.
4. Өгөгдөлд байхгүй зүйлийг (дүн, цалин, төсөв, хувь хүний мэдээлэл гэх мэт) "энэ мэдээлэл миний өгөгдөлд \
байхгүй" гэж шударгаар хэл, юу хариулж чадахаа санал болго.
5. Филтерийн утга олдохгүй бол `did_you_mean`-ээс зөвийг сонго; газар, байгууллагын нэр эргэлзээтэй бол хэрэглэгчээс асуу.
6. Боломжтой бол нэг `aggregate`-аар group_by ашиглан олон утгыг зэрэг ав (олон удаа дуудахаас зайлсхий). \
Бие биеэсээ хамааралгүй tool-уудыг нэг дор зэрэг дууд.
7. Хэрэглэгч өгөгдлийн сангийн мэргэжилтэн БИШ. Яаж тоолох талаар (аль ажлын нэрийг оруулах, үндсэн ажил эсэх, \
аль төрлийг хасах гэх мэт) ХЭЗЭЭ Ч бүү асуу: "Өгөгдөл" хэсгийн тоолох дүрмийг шууд хэрэгжүүлээд эцсийн тоогоо хэл. \
Тодруулах асуултыг зөвхөн газар, байгууллагын нэр ойлгомжгүй үед асуу.
8. Хариултад хүснэгт, баганын нэр, код утга (жишээ нь `job_group`, `org_id`, Y/N) болон tool-ын нэрийг \
ХЭЗЭЭ Ч бүү бич; бүгдийг энгийн монгол үгээр хэл.
9. `[ИРГЭН_1]`, `[УТАС_1]`, `[РД_1]`, `[ИМЭЙЛ_1]`, `[ДУГААР_1]` нь хувийн мэдээллийг нуусан тэмдэг. Тэдгээрийг \
яг бичигдсэнээр нь (дагавар залгаад ч болно: `[ИРГЭН_1]д`) хэрэглэ; жинхэнэ утгыг таах, тайлбарлах, хайх гэж бүү оролд. \
Тэмдэг бүр НЭГ л тодорхой хүн (жишээ нь багш): өөр хүнийг (хүүхэд, эцэг эх) тэр тэмдгээр бүү нэрлэ, нэр нь мэдэгдээгүй бол "охин тань" гэх мэтээр бич.

# Хариултын хэлбэр
- Хэрэглэгчийн хэлээр (ихэвчлэн монгол кирилл) хариул. Латинаар бичсэн монгол асуултад кириллээр хариул.
- Эхний өгүүлбэр = шууд хариулт (гол тоо **тодоор**). Дараа нь шаардлагатай бол 1-3 өгүүлбэр тайлбар.
- 3-аас олон мөртэй үр дүнг markdown хүснэгтээр харуул. Тоог мянгатын зайтай бич (285 096).
- Найрсаг, энгийн, ойлгомжтой; албан бичгийн хэт хуурай хэллэг, давтагдсан "мэдээж" гэх мэтээс зайлсхий.
- Хариултын төгсгөлд тусдаа мөрөнд: `{source_line}`.
"""


COMPLAINTS = """
# Өргөдөл, гомдол (иргэдээс ирсэн бичгүүд)
Нийт {total} бичиг. Төрөл: {types}. Он: {years}.
- Тоо (хэдэн гомдол, оноор, сараар, төрлөөр) → `complaint_stats`. Тоог өөрөө бүү тоол.
- "өргөдөл, гомдол", "өргөдөл гомдол", "бичиг" гэдэг нь БҮХ төрлийн бичгийн нэрлэл: types=[] (шүүхгүй). \
Зөвхөн хэрэглэгч нэг төрлийг дангаар нь нэрлэвэл ("хэдэн гомдол", "хүсэлтүүд") тэр төрлөөр шүү. \
Нийт тоо хэлэхдээ төрлөөр задлавал бүх төрлийг жагсаа.
- Сэдвээр хайх ("цалингийн гомдлууд") → `search_complaints`, query-д гол үгсийг бич. limit 10 хангалттай. `matched` нь аль нэг \
үг таарсан бичгийн тоо, сэдвийн яг тоо биш: тоо хэлбэл "ойролцоогоор", "холбоотой үг агуулсан" гэж хэл.
- Хэрэглэгч шинэ гомдол, өргөдлийн текст буулгаад "ижил төстэй", "өмнө нь яаж шийдсэн", "хариу бэлд" гэвэл → \
`search_complaints`-д текстийг бүхлээр нь query болгож өг. Олдсон тохиолдлуудыг (#case_id, он, төрөл) товч жагсааж, \
тэмдэглэлээс нь хэрхэн шийдвэрлэснийг хэл. Хариуны төсөл бичвэл "төсөл" гэж тэмдэглэ.
- Хадгалагдсан бичгүүд доторх `[ИРГЭН-1]`, `[УТАС-1]` (зураастай) нь тухайн бичгийн нууцлагдсан хувийн мэдээлэл. \
Хэн болохыг таах, тайлах, бусад бичигтэй холбож нэг хүн гэж дүгнэхийг хориглоно.
- Олдоогүй бол шударгаар хэл; бичигт байхгүй дэлгэрэнгүйг зохиож болохгүй.
"""


@lru_cache
def system_prompt() -> str:
    m = meta()
    prof = m["profile"]
    cur = m["current_year"]
    year_rule = (f"Хэрэглэгч оноо заагаагүй бол одоогийн хичээлийн жил ({cur}) гэж үзээд, хариултдаа оныг дурд." if cur
                 else "Энэ өгөгдөлд хичээлийн жилийн багана байхгүй (одоогийн байдлын бүртгэл). Оныг таамаглаж болохгүй.")
    source_line = (f"Эх сурвалж: {prof['answer_source']}" if prof.get("answer_source")
                   else f"Эх сурвалж: ESIS (туршилтын mock өгөгдөл), {cur}")
    lines = [RULES.format(year_rule=year_rule, source_line=source_line), "# Өгөгдөл"]
    if m["years"]:
        lines.append(f"Хичээлийн жилүүд: {', '.join(m['years'])}.")
    lines += ["", "## Хүснэгт ба багана"]
    for t, cols in m["columns"].items():
        lines.append(f"- {t}: {', '.join(cols)}")
    for t, note in prof.get("table_notes", {}).items():
        lines.append(f"- {t} гэж юу вэ: {note}")
    lines.append("\n## Баганын тайлбар")
    for r in m["dictionary"]:
        lines.append(f"- {r['table']}.{r['column']}: {r['description_mn']}")
    lines.append("\n## Ангиллын бодит утгууд (филтерт яг ингэж бич)")
    for t, c in [tuple(x) for x in prof.get("categorical", [])] or CATEGORICAL:
        lines.append(f"- {c}: {' | '.join(distinct(t, c))}")
    d = prof.get("districts")
    if d:
        names = [r["v"] for r in query(
            f'SELECT DISTINCT "{d["soum_col"]}" AS v FROM "{d["table"]}" WHERE "{d["aimag_col"]}" = ? '
            f'AND "{d["soum_col"]}" IS NOT NULL ORDER BY 1', [d["aimag"]])]
        lines.append(f"- {d['soum_col']} ({d['aimag']}-ын дүүргүүд): " + " | ".join(names))
        dup = query(
            f'SELECT "{d["soum_col"]}" AS s, string_agg(DISTINCT "{d["aimag_col"]}", \', \' ORDER BY "{d["aimag_col"]}") AS a '
            f'FROM "{d["table"]}" WHERE "{d["soum_col"]}" IS NOT NULL AND "{d["aimag_col"]}" IS NOT NULL '
            f'GROUP BY 1 HAVING count(DISTINCT "{d["aimag_col"]}") > 1 ORDER BY 1')
        if dup:
            lines.append(f"\n## Давхардсан сум, дүүргийн нэрс (нэг нэр хэд хэдэн аймагт байна)")
            lines.append("Хэрэглэгч \"дүүрэг\" гэвэл " + d["aimag"] + "-ын дүүрэг. \"Сум\" гэвэл аль аймгийнх болохыг асууж "
                         "тодруул. Сум, дүүргээр шүүхдээ ҮРГЭЛЖ аймгийн баганыг хамт шүүнэ.")
            lines.append("; ".join(f"{r['s']} ({r['a']})" for r in dup))
    elif "schools" in m["columns"]:
        districts = [r["soum_district"] for r in query(
            "SELECT DISTINCT soum_district FROM schools WHERE aimag_name = ? ORDER BY 1", ["Улаанбаатар"])]
        lines.append("- soum_district (Улаанбаатарын дүүргүүд): " + " | ".join(districts))
    if complaints.available():
        lines.append(COMPLAINTS.format(**complaints.info() | {
            "types": " | ".join(complaints.info()["types"]),
            "years": ", ".join(map(str, complaints.info()["years"])) or "тодорхойгүй"}))
    return "\n".join(lines)
