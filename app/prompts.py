"""System prompt, built once from the database so it stays byte-identical between requests (prompt cache)."""
from functools import lru_cache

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
2. Хэрэглэгч оноо заагаагүй бол одоогийн хичээлийн жил ({current}) гэж үзээд, хариултдаа оныг дурд.
3. Газрын нэр давхцаж болно: "Сүхбаатар" = Сүхбаатар аймаг, Улаанбаатарын Сүхбаатар дүүрэг, Сэлэнгийн төв \
Сүхбаатар сум. Ийм тохиолдолд tool дуудахаасаа өмнө аль нь болохыг богино асуулт асуу.
4. Өгөгдөлд байхгүй зүйлийг (дүн, цалин, төсөв, хувь хүний мэдээлэл гэх мэт) "энэ мэдээлэл миний өгөгдөлд \
байхгүй" гэж шударгаар хэл, юу хариулж чадахаа санал болго.
5. Филтерийн утга олдохгүй бол `did_you_mean`-ээс зөвийг сонго; эргэлзээтэй бол хэрэглэгчээс асуу.
6. Боломжтой бол нэг `aggregate`-аар group_by ашиглан олон утгыг зэрэг ав (олон удаа дуудахаас зайлсхий). \
Бие биеэсээ хамааралгүй tool-уудыг нэг дор зэрэг дууд.

# Хариултын хэлбэр
- Хэрэглэгчийн хэлээр (ихэвчлэн монгол кирилл) хариул. Латинаар бичсэн монгол асуултад кириллээр хариул.
- Эхний өгүүлбэр = шууд хариулт (гол тоо **тодоор**). Дараа нь шаардлагатай бол 1-3 өгүүлбэр тайлбар.
- 3-аас олон мөртэй үр дүнг markdown хүснэгтээр харуул. Тоог мянгатын зайтай бич (285 096).
- Найрсаг, энгийн, ойлгомжтой; албан бичгийн хэт хуурай хэллэг, давтагдсан "мэдээж" гэх мэтээс зайлсхий.
- Хариултын төгсгөлд тусдаа мөрөнд: `Эх сурвалж: ESIS (туршилтын mock өгөгдөл), {current}`.
"""


@lru_cache
def system_prompt() -> str:
    m = meta()
    lines = [RULES.format(current=m["current_year"]), "# Өгөгдөл",
             f"Хичээлийн жилүүд: {', '.join(m['years'])}.", "", "## Хүснэгт ба багана"]
    for t, cols in m["columns"].items():
        lines.append(f"- {t}: {', '.join(cols)}")
    lines.append("\n## Баганын тайлбар")
    for r in m["dictionary"]:
        lines.append(f"- {r['table']}.{r['column']}: {r['description_mn']}")
    lines.append("\n## Ангиллын бодит утгууд (филтерт яг ингэж бич)")
    for t, c in CATEGORICAL:
        lines.append(f"- {c}: {' | '.join(distinct(t, c))}")
    districts = [r["soum_district"] for r in query(
        "SELECT DISTINCT soum_district FROM schools WHERE aimag_name = ? ORDER BY 1", ["Улаанбаатар"])]
    lines.append("- soum_district (Улаанбаатарын дүүргүүд): " + " | ".join(districts))
    return "\n".join(lines)
