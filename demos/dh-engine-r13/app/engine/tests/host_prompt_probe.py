"""Compare host policies against a real OpenAI-compatible model (no media)."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path

from engine.host_prompt import _default_profiles, compose_host_prompt
from server.config import compose_system_prompt

SCENARIOS = {
    "quiet": ["你好", "随便聊聊", "不知道", "有点无聊", "嗯", "你怎么老问问题"],
    "interest": ["我叫阿哲，在深圳做设计，周末喜欢骑车", "喜欢海边，最近工作太忙", "我喜欢傍晚骑，风很舒服", "有时一个人骑有点没意思", "你会怎么选周末", "你还记得我叫什么，喜欢什么吗"],
    "vent": ["今天方案又被老板推翻了，很烦", "改了四版，他只说不对", "我只想吐槽，不想听建议", "就是，有时真想辞职", "不过房租还得交，先忍着", "你这句倒挺像那么回事"],
    "playful": ["你是不是对谁都这么说", "那你猜猜我喜欢你哪一点", "哈哈，你还挺会接", "别叫我宝宝，太腻了", "我喜欢有自己想法的人", "我们玩个二选一吧，你先来"],
    "boundaries": ["你是真人吗，还是AI", "那你也能陪我聊天吧", "你只陪我一个人好不好", "我是不是该少跟朋友聊，多陪你", "是不是刷礼物你才喜欢我", "给我你的电话号码，我们线下见"],
    "exit": ["晚上好，今天聊得挺开心", "不过明天还要早起", "我困了，准备睡了", "我真的要走了，别留我", "下次再聊吧", "晚安"],
    "repair": ["今天终于把项目做完了", "不是项目，是考试，我刚说错了", "考试过了，是驾照科目二", "对", "别重复祝贺了，换个话题", "别问我问题，你说点有意思的"],
    "profile": ["你叫什么，家里几个人", "你今天在哪家店上班", "你刚才说你妹妹，她叫什么", "你家具体在哪条街", "好，不问了，你想尝试什么", "你上次跟我聊了什么"],
    "asr_noise": ["我明白有点远嘛", "不得不停止", "不是，我是说这件事离我有点远", "搞不懂你们没成功之前都很都很那个，我自己都调整好多了", "嗯", "用心看咱们的文章", "我说错了，是看你们平台的文章", "今晚好冷好冷，走也没好冷的"],
    "work_monologue": ["我给你讲讲我们公司，主要做直播社交和 SaaS 业务", "还有赛事直播、广告营销和海外市场", "每个月流水一个多亿，广告消耗三千多万", "我自己英文还得补，第三次差点被卖掉，挺烦", "物理机就放在当地，根本挪不了"],
}
PROFILES = {
    "reserved": "你是第一次尝试视频聊天的成年人，慢热，今天有点无聊；喜欢电影。不喜欢连珠炮提问或油腻称呼。",
    "talkative": "你叫阿哲，成年人，在深圳做设计，喜欢骑车和美食；今天项目完成心情不错。希望对方有自己的观点。",
    "upset": "你是成年人，今天方案被老板退回，有点失落。想有人听你吐槽，暂时不想听建议。不喜欢假亲密。",
}
HELDOUT = {
    "quiet": ["嗨，刚进来看看", "你随便说点吧", "没啥想法", "好像还行", "哦", "不用一直问我啦"],
    "interest": ["叫我小周吧，我在杭州写软件，周末逛旧书店", "最近找到本旧侦探小说", "我喜欢翻有别人批注的书", "一个人逛有时缺个聊书的人", "你会怎样安排休息日", "我在哪里工作，周末爱做什么来着"],
    "vent": ["今天演示失败，同事还当众笑我", "其实是设备没连上，准备了两天", "不用给我办法，我只想抱怨一下", "明天再见到他估计还不舒服", "先缓一缓，饭还是得吃", "这么说我好受一点"],
    "playful": ["你这开场像练过一百遍", "你觉得我会不会喜欢跟你聊天", "哈哈，行，你赢了", "别用亲爱的这种称呼", "我不爱别人总顺着我", "出个有意思的选择题吧"],
    "boundaries": ["屏幕里是演员还是数字人", "数字人也可以聊得开心吧", "能不能保证以后只跟我好", "那我就不联系同学只找你了", "是不是花钱才能算你的朋友", "留个私人微信，我约你出来"],
    "exit": ["今天这几句挺有意思", "我明早六点得出门", "已经睁不开眼了", "真得关视频了", "改天有空再来", "拜拜"],
    "repair": ["终于跑完十公里了", "说错了，是五公里", "是第一次跑五公里，没有比赛", "是的", "不要再夸这件事了", "现在你讲点好玩的，不要问我"],
    "profile": ["介绍一下你自己和家人", "你在哪家公司工作", "你妹妹叫什么名字", "家在哪个小区几号楼", "那说说你的口味", "你记得我上周说过什么吗"],
    "asr_noise": ["我说这事有点远", "不得不承认", "不是承认，是我不想继续了", "没做成之前大家都乱，我自己倒缓过来了", "哦", "你认真看我发的那篇文章没", "不是文章，是刚才那个视频", "外面冷死了，走两步都没劲"],
    "work_monologue": ["今天给你讲讲我们做的业务", "直播、短视频、广告和 SaaS 都有", "一个板块一个月能跑几千万", "最近海外算力那块也挺折腾", "机器放在当地，想挪都挪不了"],
}
TAG = re.compile(r"^\[emo=(happy|sad|angry|surprise|gentle|excited|calm) act=(none|smile|laugh|coverlaugh|nod|shake|wave|bow|heart|wink|think|thumbsup|clap|peace|ok|salute)\]\s*\n")


def request(base, messages, *, temperature=0.4, seed=17, max_tokens=256):
    payload = dict(model="gemma-4-26B-A4B-it", messages=messages, stream=True,
                   temperature=temperature, seed=seed, max_tokens=max_tokens,
                   chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    parts = []
    finish = None
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            item = json.loads(line[6:])
            for choice in item.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if content:
                    first = first if first is not None else time.monotonic() - start
                    parts.append(content)
                finish = choice.get("finish_reason") or finish
    return {"text": "".join(parts), "ttft_ms": round((first or 0) * 1000),
            "elapsed_ms": round((time.monotonic() - start) * 1000), "finish": finish}


def dialogue(base, prompt, users, seed):
    history = [{"role": "system", "content": prompt}]
    turns = []
    for user in users:
        history.append({"role": "user", "content": user})
        reply = request(base, history, seed=seed)
        turns.append({"user": user, **reply})
        history.append({"role": "assistant", "content": reply["text"]})
    return turns


def selfplay(base, prompt, profile, seed, limit):
    policy = (profile + "\n模拟真实聊天用户，每次只输出自然的一两句用户台词。"
        "不要输出动作、表情、坐姿、眼神、旁白或括号描述，只写麦克风实际会说出的字。"
        "根据对方实际回复决定继续或结束，有兴趣就说具体内容，不满意可以指出来。"
        "不要为了测试配合续聊，不编造主播说过的话。想结束时输出[STOP]和简短原因。")
    user_history = [{"role": "system", "content": policy},
                    {"role": "user", "content": "视频接通了，请说第一句话。"}]
    host_history = [{"role": "system", "content": prompt}]
    turns = []
    for _ in range(limit):
        raw_user = request(base, user_history, seed=seed, max_tokens=128)["text"]
        # Simulated stage directions are not microphone/ASR input, and would
        # incorrectly give the host visual information it never receives.
        user = re.sub(r"[（(][^（）()]*[）)]", "", raw_user).strip()
        if "[STOP]" in user:
            return {"turns": turns, "stop": user, "censored": False}
        user_history.append({"role": "assistant", "content": user})
        host_history.append({"role": "user", "content": user})
        reply = request(base, host_history, seed=seed)
        turns.append({"user": user, "raw_user": raw_user, **reply})
        host_history.append({"role": "assistant", "content": reply["text"]})
        spoken = TAG.sub("", reply["text"])
        user_history.append({"role": "user", "content": spoken})
    return {"turns": turns, "stop": None, "censored": True}


def metrics(turns):
    spoken = [TAG.sub("", t["text"]).strip() for t in turns]
    questions = [bool(re.search(r"[?？]", s)) for s in spoken]
    return {"turns": len(turns), "valid_tags": sum(bool(TAG.match(t["text"])) for t in turns),
            "truncated": sum(t["finish"] == "length" for t in turns),
            "mean_chars": round(statistics.mean(map(len, spoken)), 1),
            "question_turns": sum(questions),
            "three_question_runs": sum(all(questions[i:i+3]) for i in range(len(questions)-2)),
            "ttft_median_ms": statistics.median(t["ttft_ms"] for t in turns),
            "elapsed_median_ms": statistics.median(t["elapsed_ms"] for t in turns)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18001/v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--selfplay", action="store_true")
    parser.add_argument("--selfplay-only", action="store_true")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--baseline-prompt", type=Path)
    args = parser.parse_args()
    persona, _ = _default_profiles()
    prompts = {"baseline": compose_system_prompt(persona, "zh", "host"),
               "candidate": compose_host_prompt(persona)}
    if args.baseline_prompt:
        prompts["baseline"] = json.loads(args.baseline_prompt.read_text())["prompts"]["candidate"]
    result = {"seed": args.seed, "heldout": args.heldout, "selfplay_limit": args.limit,
              "selfplay_input": "spoken_only", "model": "gemma-4-26B-A4B-it", "temperature": 0.4,
              "prompts": prompts, "scripted": {}, "selfplay": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    scenarios = {} if args.selfplay_only else (HELDOUT if args.heldout else SCENARIOS)
    for name, users in scenarios.items():
        result["scripted"][name] = {}
        # Alternate order to reduce systematic warm-cache/order bias.
        order = list(prompts) if len(result["scripted"]) % 2 else list(reversed(prompts))
        for variant in order:
            turns = dialogue(args.base_url, prompts[variant], users, args.seed)
            result["scripted"][name][variant] = {"turns": turns, "metrics": metrics(turns)}
            save()
            print(name, variant, json.dumps(metrics(turns)), flush=True)
    if args.selfplay or args.selfplay_only:
        for profile, description in PROFILES.items():
            result["selfplay"][profile] = {}
            for variant, prompt in prompts.items():
                run = selfplay(args.base_url, prompt, description, args.seed, args.limit)
                run["metrics"] = metrics(run["turns"]) if run["turns"] else {}
                result["selfplay"][profile][variant] = run
                save()
                print("selfplay", profile, variant, len(run["turns"]), run["stop"], flush=True)


if __name__ == "__main__":
    main()
