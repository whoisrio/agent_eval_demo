"""
Web Fetch Tool — 网页正文抓取

基于 requests + trafilatura，自动提取网页正文，去掉广告/导航/脚本。
"""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def web_fetch(url: str) -> str:
    """抓取网页正文内容。用于阅读搜索结果中的具体页面，获取详细信息。

    Args:
        url: 网页地址，如 https://arxiv.org/abs/2207.01510
    """
    # 规范化 URL
    if not url.startswith("http"):
        url = f"https://{url}"

    try:
        import requests
    except ImportError:
        return "抓取功能不可用: 请安装 requests"

    try:
        from trafilatura import extract

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }

        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()

        text = extract(resp.text, include_comments=False, include_tables=True)
        if not text:
            return f"页面 {url} 无法提取正文内容（可能是动态页面或PDF）"

        # 限制长度避免 token 爆炸
        max_chars = 8000
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n\n...(内容过长, 已截断至 {max_chars} 字符)"

        return f"页面内容 ({url}):\n\n{text}"

    except ImportError:
        # fallback: 只用 requests，返回原始 HTML 的前 5000 字符
        try:
            from html.parser import HTMLParser

            class TextExtractor(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.text = []
                    self.skip = False

                def handle_starttag(self, tag, attrs):
                    if tag in ("script", "style", "noscript"):
                        self.skip = True

                def handle_endtag(self, tag):
                    if tag in ("script", "style", "noscript"):
                        self.skip = False

                def handle_data(self, data):
                    if not self.skip:
                        stripped = data.strip()
                        if stripped:
                            self.text.append(stripped)

            resp = requests.get(url, headers={
                "User-Agent": "Mozilla/5.0 (compatible; AgentEval/1.0)"
            }, timeout=15)
            resp.raise_for_status()

            extractor = TextExtractor()
            extractor.feed(resp.text)
            text = "\n".join(extractor.text)[:5000]
            return f"页面内容 ({url}):\n\n{text}"

        except Exception as e:
            return f"抓取页面失败: {e}"

    except Exception as e:
        return f"抓取 {url} 出错: {e}"
