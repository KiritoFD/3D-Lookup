"""Build normalized chunked corpus JSONL from CBETA TEI XML-P5 and plain text files."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from stele3d.retrieval import compact


# Common Traditional -> Simplified normalization pairs for retrieval indexing (original text is preserved).
_T2S_MAP = str.maketrans({'萬': '万', '與': '与', '專': '专', '業': '业', '叢': '丛', '東': '東', '絲': '丝', '兩': '两', '嚴': '严', '喪': '丧', '個': '个', '豐': '丰', '臨': '临', '為': '为', '麗': '丽', '舉': '举', '麼': '么', '義': '义', '烏': '乌', '樂': '乐', '喬': '喬', '習': '习', '鄉': '乡', '書': '书', '買': '买', '亂': '乱', '爭': '争', '於': '于', '虧': '亏', '雲': '云', '亞': '亚', '產': '产', '畝': '亩', '親': '亲', '億': '亿', '僅': '仅', '從': '从', '倉': '仓', '儀': '仪', '們': '们', '價': '价', '眾': '众', '優': '优', '會': '会', '傳': '传', '傷': '伤', '倫': '伦', '偽': '伪', '體': '体', '餘': '余', '佛': '佛', '作': '作', '來': '来', '例': '例', '侍': '侍', '供': '供', '依': '依', '俠': '侠', '侶': '侣', '侵': '侵', '便': '便', '係': '系', '促': '促', '俄': '俄', '俊': '俊', '俗': '俗', '保': '保', '信': '信', '修': '修', '俱': '俱', '倍': '倍', '倒': '倒', '候': '候', '借': '借', '倡': '倡', '倦': '倦', '值': '值', '假': '假', '偉': '伟', '偏': '偏', '做': '做', '停': '停', '健': '健', '側': '侧', '偶': '偶', '偷': '偷', '備': '备', '傑': '杰', '債': '债', '傾': '倾', '像': '像', '僑': '侨', '僕': '仆', '儒': '儒', '儘': '尽', '儲': '储', '償': '偿', '允': '允', '元': '元', '兄': '兄', '充': '充', '兆': '兆', '先': '先', '光': '光', '克': '克', '免': '免', '兒': '儿', '黨': '党', '入': '入', '內': '内', '八': '八', '公': '公', '六': '六', '共': '共', '關': '关', '興': '兴', '兵': '兵', '其': '其', '具': '具', '典': '典', '養': '养', '兼': '兼', '獸': '兽', '岡': '冈', '冊': '册', '再': '再', '寫': '写', '軍': '军', '農': '农', '冠': '冠', '冬': '冬', '冰': '冰', '冶': '冶', '冷': '冷', '准': '准', '涼': '凉', '凋': '凋', '凌': '凌', '幾': '几', '鳳': '凤', '凭': '凭', '凱': '凯', '出': '出', '擊': '击', '函': '函', '刀': '刀', '分': '分', '切': '切', '刊': '刊', '刑': '刑', '劃': '划', '列': '列', '初': '初', '判': '判', '別': '别', '利': '利', '刪': '删', '刮': '刮', '到': '到', '制': '制', '刷': '刷', '券': '券', '刺': '刺', '刻': '刻', '則': '则', '削': '削', '前': '前', '剔': '剔', '剛': '刚', '剝': '剥', '剩': '剩', '剪': '剪', '副': '副', '割': '割', '創': '创', '劇': '剧', '劍': '剑', '劑': '剂', '力': '力', '功': '功', '加': '加', '助': '助', '努': '努', '劫': '劫', '勵': '励', '勁': '劲', '勞': '劳', '勝': '胜', '勳': '勋', '勸': '劝', '勾': '勾', '勿': '勿', '包': '包', '匆': '匆', '化': '化', '北': '北', '匯': '汇', '區': '区', '十': '十', '千': '千', '升': '升', '午': '午', '半': '半', '華': '华', '協': '协', '卑': '卑', '卒': '卒', '卓': '卓', '單': '单', '賣': '卖', '南': '南', '博': '博', '占': '占', '卡': '卡', '印': '印', '危': '危', '卻': '却', '卵': '卵', '卷': '卷', '廠': '厂', '廳': '厅', '歷': '历', '厲': '厉', '壓': '压', '厭': '厌', '原': '原', '廁': '厕', '廂': '厢', '廈': '厦', '廚': '厨', '去': '去', '縣': '县', '參': '参', '又': '又', '及': '及', '友': '友', '雙': '双', '發': '发', '叔': '叔', '取': '取', '受': '受', '變': '变', '敘': '叙', '疊': '叠', '口': '口', '古': '古', '句': '句', '另': '另', '只': '只', '叫': '叫', '召': '召', '叮': '叮', '可': '可', '台': '台', '史': '史', '右': '右', '葉': '叶', '號': '号', '司': '司', '嘆': '叹', '吃': '吃', '各': '各', '合': '合', '吊': '吊', '同': '同', '名': '名', '後': '后', '吐': '吐', '向': '向', '嚇': '吓', '君': '君', '吝': '吝', '吞': '吞', '吟': '吟', '含': '含', '聽': '听', '啟': '启', '吳': '吴', '吸': '吸', '吹': '吹', '吻': '吻', '吼': '吼', '吾': '吾', '呀': '呀', '呂': '吕', '呆': '呆', '呈': '呈', '告': '告', '周': '周', '味': '味', '呵': '呵', '呼': '呼', '命': '命', '和': '和', '咀': '咀', '哀': '哀', '品': '品', '哄': '哄', '響': '响', '唐': '唐', '喚': '唤', '問': '问', '商': '商', '善': '善', '喇': '喇', '喉': '喉', '喊': '喊', '喘': '喘', '喜': '喜', '喝': '喝', '喧': '喧', '喻': '喻', '嗚': '呜', '嗟': '嗟', '嗣': '嗣', '嘉': '嘉', '嘔': '呕', '嘗': '尝', '嘯': '啸', '嘲': '嘲', '嘴': '嘴', '嘶': '嘶', '撫': '抚', '器': '器', '噪': '噪', '噬': '噬', '囂': '嚣', '囊': '囊', '因': '因', '團': '团', '園': '园', '困': '困', '圍': '围', '固': '固', '國': '国', '圖': '图', '圓': '圆', '圈': '圈', '土': '土', '在': '在', '圭': '圭', '地': '地', '場': '场', '均': '均', '坊': '坊', '坎': '坎', '坐': '坐', '坑': '坑', '坡': '坡', '坦': '坦', '坤': '坤', '坪': '坪', '垂': '垂', '型': '型', '垢': '垢', '墊': '垫', '埃': '埃', '埋': '埋', '城': '城', '域': '域', '執': '执', '培': '培', '基': '基', '堂': '堂', '堅': '坚', '堆': '堆', '墮': '堕', '堡': '堡', '堤': '堤', '堪': '堪', '報': '報', '堵': '堵', '塊': '块', '塌': '塌', '塑': '塑', '塔': '塔', '塗': '涂', '塞': '塞', '填': '填', '塵': '尘', '境': '境', '墓': '墓', '增': '增', '墜': '坠', '墨': '墨', '墩': '墩', '壁': '壁', '壘': '垒', '壞': '坏', '壟': '垄', '壯': '壮', '壽': '寿', '夠': '够', '夢': '梦', '夥': '伙', '天': '天', '太': '太', '夫': '夫', '央': '央', '失': '失', '夷': '夷', '誇': '夸', '夾': '夹', '奪': '夺', '奇': '奇', '奈': '奈', '奉': '奉', '奮': '奋', '奏': '奏', '契': '契', '奔': '奔', '獎': '奖', '套': '套', '奧': '奥', '女': '女', '奴': '奴', '奶': '奶', '奸': '奸', '她': '她', '好': '好', '如': '如', '妝': '妆', '婦': '妇', '媽': '妈', '妖': '妖', '妙': '妙', '妥': '妥', '妨': '妨', '妹': '妹', '妻': '妻', '始': '始', '姐': '姐', '姑': '姑', '姓': '姓', '委': '委', '姿': '姿', '威': '威', '娃': '娃', '娘': '娘', '娜': '娜', '娛': '娱', '婁': '娄', '婆': '婆', '婚': '婚', '媒': '媒', '媚': '媚', '媳': '媳', '嫌': '嫌', '嫁': '嫁', '嫂': '嫂', '嫉': '嫉', '嫩': '嫩', '嫻': '娴', '嬰': '婴', '子': '子', '孔': '孔', '孕': '孕', '字': '字', '存': '存', '孫': '孙', '孝': '孝', '孟': '孟', '季': '季', '孤': '孤', '學': '学', '孩': '孩', '宅': '宅', '宇': '宇', '守': '守', '安': '安', '宋': '宋', '完': '完', '宏': '宏', '宗': '宗', '官': '官', '宙': '宙', '定': '定', '宜': '宜', '寶': '宝', '實': '实', '客': '客', '宣': '宣', '室': '室', '宮': '宫', '宰': '宰', '害': '害', '宴': '宴', '宵': '宵', '家': '家', '容': '容', '宿': '宿', '寂': '寂', '寄': '寄', '密': '密', '富': '富', '寒': '寒', '寓': '寓', '察': '察', '寡': '寡', '寢': '寝', '寧': '宁', '審': '审', '寬': '宽', '寵': '宠', '寸': '寸', '對': '对', '寺': '寺', '尋': '寻', '導': '导', '將': '将', '尊': '尊', '小': '小', '少': '少', '爾': '尔', '尖': '尖', '尚': '尚', '尤': '尤', '就': '就', '尷': '尴', '尬': '尬', '尸': '尸', '尹': '尹', '尺': '尺', '尼': '尼', '盡': '尽', '尾': '尾', '尿': '尿', '局': '局', '屁': '屁', '層': '层', '居': '居', '屆': '届', '屋': '屋', '屍': '尸', '屏': '屏', '展': '展', '屬': '属', '屠': '屠', '屢': '屡', '履': '履', '山': '山', '屹': '屹', '岐': '岐', '岩': '岩', '岫': '岫', '嶺': '岭', '岸': '岸', '島': '岛', '峽': '峡', '峰': '峰', '峻': '峻', '崇': '崇', '崎': '崎', '崑': '昆', '崖': '崖', '崗': '岗', '嵐': '岚', '嵩': '嵩', '巍': '巍', '川': '川', '州': '州', '巡': '巡', '巢': '巢', '工': '工', '左': '左', '巧': '巧', '巨': '巨', '差': '差', '己': '己', '已': '已', '巳': '巳', '巴': '巴', '巷': '巷', '幣': '币', '市': '市', '布': '布', '帥': '帅', '帆': '帆', '師': '师', '希': '希', '帳': '帐', '帶': '带', '常': '常', '帽': '帽', '幅': '幅', '幕': '幕', '幟': '帜', '幫': '帮', '干': '干', '平': '平', '年': '年', '幸': '幸', '幹': '干', '幻': '幻', '幼': '幼', '幽': '幽', '庇': '庇', '床': '床', '序': '序', '底': '底', '店': '店', '府': '府', '度': '度', '座': '座', '庫': '库', '庭': '庭', '庵': '庵', '庶': '庶', '康': '康', '庸': '庸', '廊': '廊', '廟': '庙', '廣': '广', '延': '延', '廷': '廷', '建': '建', '開': '开', '異': '异', '棄': '弃', '弄': '弄', '弊': '弊', '式': '式', '引': '引', '弗': '弗', '弘': '弘', '弟': '弟', '張': '张', '彌': '弥', '弦': '弦', '弧': '弧', '彎': '弯', '弱': '弱', '彈': '弹', '強': '强', '歸': '归', '當': '当', '錄': '录', '彙': '汇', '形': '形', '彥': '彦', '彩': '彩', '彫': '雕', '彬': '彬', '彭': '彭', '影': '影', '彷': '彷', '役': '役', '彼': '彼', '往': '往', '征': '征', '待': '待', '很': '很', '律': '律', '徊': '徊', '得': '得', '復': '复', '循': '循', '微': '微', '徵': '征', '德': '德', '徹': '彻', '心': '心', '必': '必', '忌': '忌', '忍': '忍', '志': '志', '忘': '忘', '忙': '忙', '忠': '忠', '快': '快', '念': '念', '忽': '忽', '懷': '怀', '態': '态', '怎': '怎', '怒': '怒', '思': '思', '怠': '怠', '性': '性', '急': '急', '怨': '怨', '怪': '怪', '怯': '怯', '總': '总', '戀': '恋', '恆': '恒', '恐': '恐', '恕': '恕', '恢': '恢', '恥': '耻', '恨': '恨', '恩': '恩', '恪': '恪', '恭': '恭', '息': '息', '恰': '恰', '懇': '恳', '惡': '恶', '惱': '恼', '悄': '悄', '悉': '悉', '悔': '悔', '悟': '悟', '患': '患', '悲': '悲', '悶': '闷', '情': '情', '惆': '惆', '惜': '惜', '惠': '惠', '惰': '惰', '想': '想', '愁': '愁', '愉': '愉', '意': '意', '愚': '愚', '愛': '爱', '感': '感', '愧': '愧', '慈': '慈', '慌': '慌', '慎': '慎', '慕': '慕', '慘': '惨', '慢': '慢', '慣': '惯', '慧': '慧', '慨': '慨', '慮': '虑', '慰': '慰', '慶': '庆', '憂': '忧', '憎': '憎', '憐': '怜', '憑': '凭', '憲': '宪', '憶': '忆', '懂': '懂', '應': '应', '懶': '懒', '懼': '惧', '成': '成', '我': '我', '戒': '戒', '戰': '战', '截': '截', '戴': '戴', '戶': '户', '房': '房', '所': '所', '扁': '扁', '扇': '扇', '手': '手', '才': '才', '扎': '扎', '撲': '扑', '扒': '扒', '打': '打', '扔': '扔', '托': '托', '扛': '扛', '扣': '扣', '擴': '扩', '掃': '扫', '揚': '扬', '扭': '扭', '扯': '扯', '擾': '扰', '扳': '扳', '扶': '扶', '批': '批', '找': '找', '承': '承', '技': '技', '抄': '抄', '把': '把', '抑': '抑', '抓': '抓', '投': '投', '抗': '抗', '折': '折', '拋': '抛', '搶': '抢', '護': '护', '披': '披', '抬': '抬', '抱': '抱', '抵': '抵', '抹': '抹', '押': '押', '抽': '抽', '拂': '拂', '拆': '拆', '擔': '担', '拉': '拉', '拌': '拌', '拍': '拍', '拐': '拐', '拒': '拒', '拓': '拓', '拔': '拔', '拖': '拖', '拗': '拗', '拘': '拘', '拙': '拙', '招': '招', '拜': '拜', '擬': '拟', '攏': '拢', '揀': '拣', '擁': '拥', '攔': '拦', '擰': '拧', '撥': '拨', '擇': '择', '括': '括', '拭': '拭', '拯': '拯', '拱': '拱', '拳': '拳', '拷': '拷', '拚': '拼', '拽': '拽', '拾': '拾', '拿': '拿', '持': '持', '掛': '挂', '指': '指', '按': '按', '挑': '挑', '挖': '挖', '挨': '挨', '挪': '挪', '挫': '挫', '振': '振', '挺': '挺', '挽': '挽', '挾': '挟', '捆': '捆', '捉': '捉', '捍': '捍', '捎': '捎', '捏': '捏', '捐': '捐', '捕': '捕', '撈': '捞', '損': '损', '撿': '捡', '換': '换', '搗': '捣', '捧': '捧', '捨': '舍', '據': '据', '捲': '卷', '捶': '捶', '捷': '捷', '捺': '捺', '捻': '捻', '掀': '掀', '授': '授', '掉': '掉', '掌': '掌', '掏': '掏', '排': '排', '掘': '掘', '掙': '挣', '掠': '掠', '採': '采', '探': '探', '接': '接', '控': '控', '推': '推', '掩': '掩', '措': '措', '描': '描', '提': '提', '插': '插', '握': '握', '揣': '揣', '揩': '揩', '揪': '揪', '揭': '揭', '揮': '挥', '援': '援', '搏': '搏', '搓': '搓', '搜': '搜', '搞': '搞', '搬': '搬', '搭': '搭', '攜': '携', '攝': '摄', '擺': '摆', '搖': '摇', '摔': '摔', '摘': '摘', '摩': '摩', '摸': '摸', '摹': '摹', '撐': '撑', '撒': '撒', '撞': '撞', '撤': '撤', '聊': '聊', '播': '播', '撮': '撮', '撰': '撰', '撻': '挞', '撼': '撼', '擋': '挡', '操': '操', '擎': '擎', '擒': '擒', '擠': '挤', '獻': '献', '犧': '牲', '觀': '观', '經': '经', '時': '时', '世': '世', '文': '文', '殊': '殊', '法': '法', '無': '无', '量': '量', '諸': '诸', '生': '生', '積': '积', '涅': '涅', '槃': '槃', '菩': '菩', '薩': '萨', '阿': '阿', '難': '难', '羅': '罗', '漢': '汉', '迦': '迦', '釋': '释', '牟': '牟', '頂': '顶', '首': '首', '楞': '楞', '覺': '觉', '維': '维', '詰': '詰', '金': '金', '般': '般', '若': '若', '波': '波', '蜜': '蜜', '多': '多', '大': '大', '懺': '忏', '願': '愿', '離': '离', '苦': '苦', '莊': '庄', '清': '清', '淨': '净', '明': '明', '智': '智', '解': '解', '脫': '脱', '三': '三', '昧': '昧', '福': '福', '緣': '缘', '果': '果', '障': '障', '輪': '轮', '迴': '回', '死': '死', '煩': '烦', '道': '道', '讚': '赞', '歎': '叹', '禮': '礼', '訊': '讯', '說': '说', '聞': '闻', '讀': '读', '誦': '诵', '流': '流', '理': '理', '相': '相', '真': '真', '界': '界', '一': '一', '西': '西', '譯': '译', '代': '代', '碑': '碑', '銘': '铭', '誌': '志', '造': '造', '記': '記', '皇': '皇', '貞': '贞', '永': '永', '徽': '徽', '龍': '龙', '門': '门', '敦': '敦', '煌': '煌', '石': '石'})


def to_simplified(text: str) -> str:
    return text.replace("黃", "黄").translate(_T2S_MAP)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_cbeta_xml(xml_path: Path) -> list[dict]:
    """Parse one CBETA TEI P5 XML file into per-juan document dicts."""
    root = ET.parse(xml_path).getroot()
    title = xml_path.stem
    edition = "CBETA"
    for el in root.iter():
        lname = _local_name(el.tag)
        if lname == "title" and el.text and el.text.strip():
            title = el.text.strip()
            break

    # Walk body, splitting at <milestone unit="juan" n="..."/>
    body = None
    for el in root.iter():
        if _local_name(el.tag) == "body":
            body = el
            break
    if body is None:
        return []

    skip_tags = {"note", "rdg", "fw", "figDesc"}
    docs = []
    cur_juan = "001"
    buf: list[str] = []

    def _flush():
        raw = re.sub(r"\s+", "", "".join(buf))
        if raw:
            docs.append({
                "doc_id": f"{xml_path.stem}_j{cur_juan}",
                "title": title,
                "juan": cur_juan,
                "edition": edition,
                "url": str(xml_path),
                "text": raw,
            })

    def _walk(node):
        nonlocal cur_juan
        lname = _local_name(node.tag)
        if lname in skip_tags:
            return
        if lname == "milestone" and node.attrib.get("unit") == "juan":
            _flush()
            buf.clear()
            cur_juan = node.attrib.get("n", cur_juan).zfill(3)
        if node.text:
            buf.append(node.text)
        for child in node:
            _walk(child)
            if child.tail:
                buf.append(child.tail)

    _walk(body)
    _flush()
    return docs


def parse_txt_file(txt_path: Path) -> list[dict]:
    text = re.sub(r"\s+", "", txt_path.read_text(encoding="utf-8", errors="ignore"))
    if not text:
        return []
    return [{
        "doc_id": txt_path.stem,
        "title": txt_path.stem,
        "juan": "001",
        "edition": "CBETA-TXT" if "cbeta" in str(txt_path).lower() else "TXT",
        "url": str(txt_path),
        "text": text,
    }]


def parse_markdown_file(md_path: Path) -> list[dict]:
    """Split Cinaclassics markdown into per-section docs using # / ## headings."""
    docs = []
    cur_title = md_path.stem
    cur_sub = "001"
    buf: list[str] = []
    sec_idx = 0

    def _flush():
        nonlocal sec_idx
        raw = re.sub(r"\s+", "", "".join(buf))
        if len(raw) >= 32:
            sec_idx += 1
            docs.append({
                "doc_id": f"{md_path.stem}_{sec_idx:05d}",
                "title": cur_title,
                "juan": cur_sub,
                "edition": "Cinaclassics",
                "url": str(md_path),
                "text": raw,
            })

    for line in md_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            _flush()
            buf.clear()
            heading = s.lstrip("#").strip()
            if s.startswith("##"):
                cur_sub = heading[:32] or cur_sub
            else:
                cur_title = heading[:48] or md_path.stem
                cur_sub = "001"
            continue
        if s.startswith(">") or s.startswith("---"):
            continue
        buf.append(s)
    _flush()
    return docs


def parse_jsonl_file(jsonl_path: Path) -> list[dict]:
    """Parse gujilab chinese-classical-corpus JSONL."""
    docs = []
    if jsonl_path.name == "download_manifest.json":
        return docs
    with jsonl_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("text") or row.get("content") or ""
            if isinstance(text, list):
                text = "".join(str(x) for x in text)
            text = re.sub(r"\s+", "", str(text))
            if len(text) < 32:
                continue
            title = str(row.get("title") or row.get("book") or jsonl_path.stem)[:48]
            juan = str(row.get("juan") or row.get("chapter") or f"{i + 1:05d}")[:32]
            docs.append({
                "doc_id": f"{jsonl_path.stem}_{i + 1:06d}",
                "title": title,
                "juan": juan,
                "edition": "classical-corpus",
                "url": str(jsonl_path),
                "text": text,
            })
    return docs


def chunk_document(doc: dict, chunk_size: int = 192, overlap: int = 32) -> list[dict]:
    text = doc["text"]
    if not text:
        return []
    stride = max(1, chunk_size - overlap)
    chunks = []
    idx = 0
    pos = 0
    while pos < len(text):
        seg = text[pos : pos + chunk_size]
        if len(seg) >= 32 or not chunks:
            chunks.append({
                "chunk_id": f"{doc['doc_id']}_c{idx:04d}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "juan": doc["juan"],
                "edition": doc["edition"],
                "url": doc["url"],
                "text": seg,
                "norm_text": to_simplified(compact(seg)),
            })
            idx += 1
        if pos + chunk_size >= len(text):
            break
        pos += stride
    return chunks


def build_corpus(
    input_dir: Path,
    out_dir: Path,
    *,
    max_files: int = 0,
    chunk_size: int = 192,
    overlap: int = 32,
    holdout_ratio: float = 0.1,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_files = sorted(input_dir.rglob("*.xml"))
    txt_files = sorted(input_dir.rglob("*.txt"))
    md_files = sorted(input_dir.rglob("*.md"))
    jsonl_files = sorted(input_dir.rglob("*.jsonl"))
    all_files = xml_files + txt_files + md_files + jsonl_files
    if max_files > 0:
        all_files = all_files[:max_files]

    all_docs = []
    for fpath in all_files:
        try:
            suf = fpath.suffix.lower()
            if suf == ".xml":
                all_docs.extend(parse_cbeta_xml(fpath))
            elif suf == ".md":
                all_docs.extend(parse_markdown_file(fpath))
            elif suf == ".jsonl":
                all_docs.extend(parse_jsonl_file(fpath))
            else:
                all_docs.extend(parse_txt_file(fpath))
        except Exception:
            continue

    # Split strictly by work/doc_id into in_corpus vs out_of_corpus
    doc_ids = sorted({d["doc_id"] for d in all_docs})
    step = max(1, int(round(1.0 / max(holdout_ratio, 1e-6))))
    holdout_ids = {doc_ids[i] for i in range(0, len(doc_ids), step)} if holdout_ratio > 0 else set()

    in_chunks_path = out_dir / "corpus_in.jsonl"
    out_docs_path = out_dir / "holdout_docs.jsonl"
    in_count = 0
    out_count = 0
    with in_chunks_path.open("w", encoding="utf-8") as f_in, out_docs_path.open("w", encoding="utf-8") as f_out:
        for doc in all_docs:
            if doc["doc_id"] in holdout_ids:
                f_out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                out_count += 1
            else:
                for ch in chunk_document(doc, chunk_size=chunk_size, overlap=overlap):
                    f_in.write(json.dumps(ch, ensure_ascii=False) + "\n")
                    in_count += 1

    meta = {
        "files_scanned": len(all_files),
        "total_docs": len(all_docs),
        "in_corpus_docs": len(all_docs) - out_count,
        "in_corpus_chunks": in_count,
        "holdout_docs": out_count,
    }
    (out_dir / "corpus_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=192)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--holdout-ratio", type=float, default=0.1)
    args = parser.parse_args()
    meta = build_corpus(
        Path(args.input_dir),
        Path(args.output_dir),
        max_files=args.max_files,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        holdout_ratio=args.holdout_ratio,
    )
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
