"""
file_handler.py
支持文件类型：PDF、图片、CSV/Excel、代码文件、纯文本
"""

import base64
import io
from pathlib import Path

# ─────────────────── 类型定义 ───────────────────

# 各类型对应的扩展名
PDF_EXTS   = {".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
CSV_EXTS   = {".csv", ".tsv"}
EXCEL_EXTS = {".xlsx", ".xls"}
CODE_EXTS  = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".sh",
    ".bash", ".sql", ".html", ".css", ".json", ".yaml", ".yml",
    ".toml", ".xml", ".md", ".r",
}
TEXT_EXTS  = {".txt", ".log", ".env", ".ini", ".cfg"}

# 语言映射（用于代码块标记）
CODE_LANG_MAP = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".jsx": "jsx",   ".tsx": "tsx",       ".java": "java",
    ".c": "c",       ".cpp": "cpp",       ".cs": "csharp",
    ".go": "go",     ".rs": "rust",       ".rb": "ruby",
    ".php": "php",   ".swift": "swift",   ".kt": "kotlin",
    ".sh": "bash",   ".bash": "bash",     ".sql": "sql",
    ".html": "html", ".css": "css",       ".json": "json",
    ".yaml": "yaml", ".yml": "yaml",      ".toml": "toml",
    ".xml": "xml",   ".md": "markdown",   ".r": "r",
}

MAX_TEXT_CHARS = 12_000   # 注入 context 的最大字符数（避免超出 token 限制）
MAX_CSV_ROWS   = 50       # CSV 最多注入多少行原始数据


# ─────────────────── 核心函数 ───────────────────

def get_file_type(filename: str) -> str:
    """根据扩展名判断文件类型，返回 'pdf'/'image'/'csv'/'excel'/'code'/'text'/'unknown'"""
    ext = Path(filename).suffix.lower()
    if ext in PDF_EXTS:    return "pdf"
    if ext in IMAGE_EXTS:  return "image"
    if ext in CSV_EXTS:    return "csv"
    if ext in EXCEL_EXTS:  return "excel"
    if ext in CODE_EXTS:   return "code"
    if ext in TEXT_EXTS:   return "text"
    return "unknown"


def process_uploaded_file(uploaded_file) -> dict:
    """
    处理上传文件，返回结构化结果：
    {
        "type":         str,   # pdf / image / csv / excel / code / text / unknown
        "filename":     str,
        "display":      str,   # 在聊天界面展示给用户看的摘要
        "context_text": str,   # 注入给 AI 的文字 context（image 类型为空）
        "image_b64":    str,   # 仅 image 类型有值：base64 编码
        "image_mime":   str,   # 仅 image 类型有值：如 image/png
        "error":        str,   # 解析失败时的错误信息
    }
    """
    filename  = uploaded_file.name
    file_type = get_file_type(filename)
    raw_bytes = uploaded_file.read()

    result = {
        "type": file_type,
        "filename": filename,
        "display": "",
        "context_text": "",
        "image_b64": "",
        "image_mime": "",
        "error": "",
    }

    try:
        if file_type == "pdf":
            _process_pdf(raw_bytes, result)
        elif file_type == "image":
            _process_image(raw_bytes, filename, result)
        elif file_type == "csv":
            _process_csv(raw_bytes, filename, result)
        elif file_type == "excel":
            _process_excel(raw_bytes, filename, result)
        elif file_type in ("code", "text"):
            _process_text(raw_bytes, filename, file_type, result)
        else:
            result["error"] = f"暂不支持 {Path(filename).suffix} 类型的文件"
    except Exception as e:
        result["error"] = str(e)

    return result


# ─────────────────── 各类型处理 ───────────────────

def _process_pdf(raw_bytes: bytes, result: dict):
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("请先安装依赖：pip install pdfplumber")

    text_parts = []
    with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
        total_pages = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            t = page.extract_text()
            if t:
                text_parts.append(f"[第 {i+1} 页]\n{t}")

    full_text = "\n\n".join(text_parts)
    truncated = full_text[:MAX_TEXT_CHARS]
    was_cut   = len(full_text) > MAX_TEXT_CHARS

    result["display"] = f"📄 PDF 文件，共 {total_pages} 页，已提取 {len(full_text)} 字符{'（已截断）' if was_cut else ''}"
    result["context_text"] = (
        f"以下是用户上传的 PDF 文件《{result['filename']}》的内容"
        f"（共 {total_pages} 页{'，内容过长已截取前段' if was_cut else ''}）：\n\n"
        f"{truncated}"
    )


def _process_image(raw_bytes: bytes, filename: str, result: dict):
    ext      = Path(filename).suffix.lower().lstrip(".")
    mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                "gif": "image/gif",  "webp": "image/webp", "bmp": "image/bmp"}
    mime = mime_map.get(ext, f"image/{ext}")

    result["image_b64"]  = base64.b64encode(raw_bytes).decode()
    result["image_mime"] = mime
    result["display"]    = f"🖼️ 图片文件：{filename}（{len(raw_bytes) // 1024} KB）"


def _process_csv(raw_bytes: bytes, filename: str, result: dict):
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("请先安装依赖：pip install pandas")

    sep = "\t" if filename.endswith(".tsv") else ","
    df  = pd.read_csv(io.BytesIO(raw_bytes), sep=sep)

    rows, cols = df.shape
    col_names  = ", ".join(df.columns.tolist())
    stats      = df.describe(include="all").to_string()
    sample     = df.head(MAX_CSV_ROWS).to_string(index=False)

    result["display"] = f"📊 CSV 文件：{rows} 行 × {cols} 列，列名：{col_names}"
    result["context_text"] = (
        f"用户上传了 CSV 文件《{filename}》，共 {rows} 行 × {cols} 列。\n\n"
        f"**列名**：{col_names}\n\n"
        f"**统计摘要**：\n{stats}\n\n"
        f"**数据预览（前 {min(rows, MAX_CSV_ROWS)} 行）**：\n{sample}"
    )[:MAX_TEXT_CHARS]


def _process_excel(raw_bytes: bytes, filename: str, result: dict):
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("请先安装依赖：pip install pandas openpyxl")

    xl       = pd.ExcelFile(io.BytesIO(raw_bytes))
    sheets   = xl.sheet_names
    parts    = []

    for sheet in sheets[:3]:  # 最多处理前3个 sheet
        df    = xl.parse(sheet)
        rows, cols = df.shape
        parts.append(
            f"**Sheet: {sheet}**（{rows} 行 × {cols} 列）\n"
            f"列名：{', '.join(df.columns.astype(str).tolist())}\n"
            f"{df.head(20).to_string(index=False)}"
        )

    result["display"] = f"📊 Excel 文件：{len(sheets)} 个 Sheet（{', '.join(sheets)}）"
    result["context_text"] = (
        f"用户上传了 Excel 文件《{filename}》，包含 {len(sheets)} 个工作表。\n\n"
        + "\n\n".join(parts)
    )[:MAX_TEXT_CHARS]


def _process_text(raw_bytes: bytes, filename: str, file_type: str, result: dict):
    # 尝试常见编码
    for enc in ("utf-8", "gbk", "gb2312", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("无法识别文件编码，请确认文件为文本格式")

    truncated = text[:MAX_TEXT_CHARS]
    was_cut   = len(text) > MAX_TEXT_CHARS
    ext       = Path(filename).suffix.lower()
    lang      = CODE_LANG_MAP.get(ext, "") if file_type == "code" else ""

    icon  = "💻" if file_type == "code" else "📝"
    lines = text.count("\n") + 1
    result["display"] = f"{icon} {filename}：{lines} 行{'（已截断）' if was_cut else ''}"

    code_block = f"```{lang}\n{truncated}\n```" if lang else truncated
    result["context_text"] = (
        f"用户上传了文件《{filename}》"
        f"{'（内容过长，已截取前段）' if was_cut else ''}：\n\n{code_block}"
    )


# ─────────────────── 构建发送给 AI 的 messages ───────────────────

def build_message_with_file(file_result: dict, user_text: str) -> dict | list:
    """
    根据文件类型，构建发送给 AI 的消息体。
    - 文字类文件：返回 {"role": "user", "content": str}
    - 图片文件：返回 {"role": "user", "content": list}（OpenAI vision 格式）
    """
    file_type = file_result["type"]
    prompt    = user_text or "请帮我分析这个文件。"

    if file_result.get("error"):
        return {"role": "user", "content": prompt}

    if file_type == "image":
        return {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{file_result['image_mime']};base64,{file_result['image_b64']}"
                    },
                },
                {"type": "text", "text": prompt},
            ],
        }
    else:
        combined = f"{file_result['context_text']}\n\n---\n\n用户问题：{prompt}"
        return {"role": "user", "content": combined}
