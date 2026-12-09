
import requests

# GitHub API 地址
API_URL = "https://api.github.com/search/repositories"

# 请求头
HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2026-03-10",
    "User-Agent": "OpenPick"
}


def test_github_api():

    # 搜索数据分析领域的 Python 项目
    params = {
        "q": "topic=data-science language:Python stars:>50",
        "sort": "stars",
        "order": "desc",
        "per_page": 10
    }

    print("正在连接 GitHub API...")

    try:
        response = requests.get(
            API_URL,
            headers=HEADERS,
            params=params,
            timeout=20
        )

        response.raise_for_status()

        data = response.json()

        print("\nGitHub API 连接成功！")
        print("搜索结果总数：", data["total_count"])
        print("\n前 10 个开源项目：")
        print("-" * 60)

        for repo in data["items"]:

            print("项目名称：", repo["full_name"])
            print("项目描述：", repo["description"])
            print("编程语言：", repo["language"])
            print("Stars：", repo["stargazers_count"])
            print("GitHub 地址：", repo["html_url"])
            print("-" * 60)

    except requests.exceptions.RequestException as e:
        print("GitHub API 请求失败：", e)


if __name__ == "__main__":
    test_github_api()
