import pandas as pd
import random
from collections import Counter
from .Graph_RAG import graph_rag
import uuid
import time
import json
import re
import requests
from concurrent.futures import ThreadPoolExecutor
from scripts.utils import x_month_ago, map_dates_to_linear_weights
import networkx as nx
import numpy as np
import sys

sys.path.insert(0, sys.path[0] + "/../")
from scripts.utils import generate_prompt_ll3, strip_model_thinking
from scripts.llm_api import gpt_auth_headers, gpt_chat_completions_url


class steps_rag(graph_rag):
    def __init__(self, client, time_series, summary, maper, embeder, preload_doc_path, style, language,
                 parallel_questions=1, max_tokens=1000):
        super().__init__(client, time_series, summary, maper, embeder, preload_doc_path, style, language)
        self.graph = None
        self.stat_dict = None
        self.num_rw = 100  # the total number of random walk
        self.depth_rw = 10  # the depth of one random walk
        self.parallel_questions = max(1, int(parallel_questions))
        self.max_tokens = int(max_tokens)
        # Single-perspective answers need far fewer tokens; cap avoids repeat-until-truncate.
        self.single_question_max_tokens = min(self.max_tokens, 220)

    @staticmethod
    def _single_answer_stop():
        return ["\n\nPerspective:", "\nPerspective:", "\nassistant", "assistant"]

    @staticmethod
    def _parse_single_perspective_answer(text):
        """Keep only the first structured block; drop model self-revisions."""
        if not text:
            return text
        text = strip_model_thinking(str(text).strip())
        text = re.sub(r"\s*assistant\s*$", "", text, flags=re.IGNORECASE)

        match = re.search(
            r"(Perspective:\s*.+?Rationale:\s*.+?)"
            r"(?=\n\s*\n\s*Perspective:|\nassistant|\Z)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group(1).strip()

        cut = re.search(r"\n\s*\n\s*Perspective:", text, flags=re.IGNORECASE)
        if cut:
            return text[: cut.start()].strip()
        return text.split("\nassistant")[0].strip()

    def _perspective_specs(self):
        if self.language == 'zh':
            return [
                {"key": "market_share", "title": "市场份额", "focus": "关注份额提升/流失、订单增减、渠道扩张与收缩"},
                {"key": "company_strategies", "title": "公司战略", "focus": "关注并购、重组、管理层决策、资本开支与业务方向"},
                {"key": "products_performance", "title": "产品表现", "focus": "关注销量、定价能力、客户反馈、产品发布与召回"},
                {"key": "industry_status", "title": "行业状态", "focus": "关注景气周期、政策监管、行业需求与竞争格局变化"},
                {"key": "investor_sentiment", "title": "投资者情绪", "focus": "关注市场情绪、分析师观点、资金流向与预期变化"},
                {"key": "stock_risk", "title": "股票风险", "focus": "关注波动性、诉讼监管、财务不确定性与突发风险事件"},
                {"key": "competitor_status", "title": "竞争对手状态", "focus": "关注竞品发布、价格战、份额变化与对手执行力"},
                {"key": "supplier_status", "title": "供应商状态", "focus": "关注供货稳定性、成本压力、产能瓶颈与供应链中断"},
                {"key": "innovation_sustainability", "title": "创新可持续性", "focus": "关注研发节奏、技术壁垒、产品迭代与长期创新能力"}
            ]
        return [
            {"key": "market_share", "title": "market share", "focus": "track share gains/losses, demand trajectory, and channel strength"},
            {"key": "company_strategies", "title": "company strategies", "focus": "track M&A, restructuring, capex plans, and strategic direction"},
            {"key": "products_performance", "title": "products performance", "focus": "track product demand, pricing power, launch quality, and recalls"},
            {"key": "industry_status", "title": "industry status", "focus": "track cycle, regulation, demand backdrop, and structure shifts"},
            {"key": "investor_sentiment", "title": "investor sentiment", "focus": "track analyst tone, market mood, capital flows, and expectation changes"},
            {"key": "stock_risk", "title": "stock risk", "focus": "track volatility, legal/regulatory risk, earnings uncertainty, and tail risks"},
            {"key": "competitor_status", "title": "competitor status", "focus": "track competitor execution, pricing actions, launches, and share movement"},
            {"key": "supplier_status", "title": "supplier status", "focus": "track supplier reliability, costs, capacity, and disruption risk"},
            {"key": "innovation_sustainability", "title": "innovation sustainability", "focus": "track R&D continuity, moat durability, and innovation pipeline"}
        ]

    def _safe_symbol_summary(self, symbol):
        try:
            return self.business_summary.loc[(0, symbol)]['Summary']
        except Exception:
            return "N/A"

    def _build_single_question_messages(self, retrieval_prompt, symbol, spec):
        symbol_summary = self._safe_symbol_summary(symbol)
        if self.language == 'zh':
            return [
                {"role": "system", "content": "你是资深股票研究员。你将一次只评估一个维度，并给出结构化结论。"},
                {"role": "system", "content": f"""
                当前仅评估维度：{spec['title']}
                评估重点：{spec['focus']}

                请在内部执行如下思考链（不要逐条外显推理过程）：
                1) 只抽取和该维度直接相关的新闻证据，按时间先后整理。
                2) 判断每条证据对该维度的方向（正向/中性/负向）与强弱（强/中/弱）。
                3) 对近期信息给予更高权重，识别是否存在冲突信号并做消解。
                4) 给出该维度最终标签：positive / neutral / negative。
                5) 用最关键的2条证据支撑结论，并给0-1置信度。

                重要：只输出一次，不要重复、不要修订、不要模拟多轮对话。
                输出后立刻停止，Rationale 之后不要写任何内容。

                输出必须严格使用以下格式（仅一个块）：
                Perspective: {spec['title']}
                Signal: <positive|neutral|negative>
                Confidence: <0-1的小数>
                Evidence:
                - <证据1>
                - <证据2>
                Rationale: <不超过2句>
                """},
                {"role": "user", "content": f"""<Company Summary>{symbol_summary}</Company Summary>\n{retrieval_prompt}"""}
            ]
        return [
            {"role": "system", "content": "You are a senior equity analyst. Evaluate one perspective at a time and return structured output."},
            {"role": "system", "content": f"""
            Perspective to evaluate: {spec['title']}
            Focus: {spec['focus']}

            Follow this reasoning chain internally (do not reveal step-by-step hidden reasoning):
            1) Extract only evidence directly relevant to this perspective and order by time.
            2) Classify each evidence item as positive/neutral/negative and estimate strength.
            3) Weight recency higher and reconcile conflicting signals.
            4) Produce one final label: positive / neutral / negative.
            5) Support it with exactly 2 evidence points and provide confidence 0-1.

            CRITICAL: Output EXACTLY ONE block. Do NOT repeat, revise, or simulate multi-turn chat.
            Stop immediately after the Rationale line. Do not write anything after Rationale.

            Output format (single block only):
            Perspective: {spec['title']}
            Signal: <positive|neutral|negative>
            Confidence: <0-1 decimal>
            Evidence:
            - <evidence 1>
            - <evidence 2>
            Rationale: <max 2 sentences>
            """},
            {"role": "user", "content": f"""<Company Summary>{symbol_summary}</Company Summary>\n{retrieval_prompt}"""}
        ]

    def _aggregate_multi_answers(self, answers):
        sections = []
        for idx, item in enumerate(answers, start=1):
            sections.append(f"[Q{idx}] {item['title']}\n{item['answer']}")
        return "\n\n".join(sections)

    def _parallel_workers(self, total_tasks):
        return min(max(1, self.parallel_questions), total_tasks)

    def _chat_one_spec(self, retrieval_prompt, symbol, spec):
        message = self._build_single_question_messages(retrieval_prompt, symbol, spec)
        try:
            answer = self.client.chat(
                message,
                max_tokens=self.single_question_max_tokens,
                stop=self._single_answer_stop(),
            )
            answer = self._parse_single_perspective_answer(answer)
        except Exception as e:
            answer = f"vllm error: {e}"
        return {"title": spec['title'], "answer": answer}

    def _gpt_one_spec(self, retrieval_prompt, symbol, spec, url, headers):
        message = self._build_single_question_messages(retrieval_prompt, symbol, spec)
        data = {
            "model": "gpt-4o-mini",
            "messages": message,
            "temperature": 0.1,
            "max_tokens": self.single_question_max_tokens,
        }
        try:
            response = requests.post(url, headers=headers, data=json.dumps(data), timeout=30)
            answer = response.json()['choices'][0]['message']['content']
            answer = self._parse_single_perspective_answer(answer)
        except requests.exceptions.Timeout:
            answer = 'timeout error'
        except Exception:
            answer = 'api error'
        return {"title": spec['title'], "answer": answer}

    def client_reply(self, retrieval_prompt, symbol, date, ground_truth, separate_dict):
        if self.style != 'mata':
            return super().client_reply(retrieval_prompt, symbol, date, ground_truth, separate_dict)

        start_time = time.time()
        specs = self._perspective_specs()
        answers = []
        prompt_len = 0

        if hasattr(self.client, "chat"):
            workers = self._parallel_workers(len(specs))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    answers = list(executor.map(lambda s: self._chat_one_spec(retrieval_prompt, symbol, s), specs))
            else:
                answers = [self._chat_one_spec(retrieval_prompt, symbol, spec) for spec in specs]
        else:
            # local generation path is kept sequential for stability/safety.
            for spec in specs:
                message = self._build_single_question_messages(retrieval_prompt, symbol, spec)
                prompt = self.set_prompt(message)
                prompt_len += len(prompt)
                output = self.client(
                    prompt,
                    max_new_tokens=self.single_question_max_tokens,
                    eos_token_id=[self.client.tokenizer.eos_token_id,
                                  self.client.tokenizer.convert_tokens_to_ids("<|eot_id|>")],
                    do_sample=True,
                    temperature=0.1,
                    top_p=0.9,
                    pad_token_id=self.client.tokenizer.eos_token_id
                )
                answer = output[0]["generated_text"][len(prompt):]
                answer = self._parse_single_perspective_answer(answer)
                answers.append({"title": spec['title'], "answer": answer})

        result = self._aggregate_multi_answers(answers)
        end_time = time.time()
        self._append_inference_time(end_time - start_time)
        prompt_len = prompt_len if prompt_len > 0 else 'N/A'
        return self.get_dict(symbol, date, result, ground_truth, separate_dict, prompt_len)

    def gpt_reply(self, retrieval_prompt, symbol, date, ground_truth, separate_dict):
        if self.style != 'mata':
            return super().gpt_reply(retrieval_prompt, symbol, date, ground_truth, separate_dict)

        specs = self._perspective_specs()
        answers = []
        url = gpt_chat_completions_url()
        headers = gpt_auth_headers()

        workers = self._parallel_workers(len(specs))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                answers = list(executor.map(lambda s: self._gpt_one_spec(retrieval_prompt, symbol, s, url, headers), specs))
        else:
            answers = [self._gpt_one_spec(retrieval_prompt, symbol, spec, url, headers) for spec in specs]

        result = self._aggregate_multi_answers(answers)
        return self.get_dict(symbol, date, result, ground_truth, separate_dict, 'N/A')

    def steps_reply(self, symbol, date, sub_dataset, static_data, time_dict, topk):
        # **********
        start_time = time.time()
        # **********
        if self.preload_flag:
            line = self.preload_doc[(self.preload_doc['symbol'] == symbol) &
                                    (self.preload_doc['date'] == date)]['retrieved files']
            try:
                assert line.shape[0] == 1
                doc_list = line.values[0]
                separate_dict = sub_dataset[sub_dataset['url'].isin(doc_list)].to_dict(orient='records')
            except:
                print('error')
                return self.get_dict(symbol, date, 'ERROR: No preload files',
                                     'N/A',
                                     [{'url': 'empty'}],
                                     0)
        else:
            sub_dataset = sub_dataset.copy()
            static_data = static_data.copy()
            sub_dataset['uuid'] = sub_dataset['published time'].apply(lambda x: uuid.uuid4())
            static_data['uuid'] = static_data['published time'].apply(lambda x: uuid.uuid4())
            separate_dict = self.random_walk(symbol, sub_dataset, static_data, time_dict, date, topk)
        time_series, ground_truth = self.find_ground_truth(symbol, date)
        retrieval_prompt = generate_prompt_ll3(separate_dict, date, symbol, time_series, self.language)
        # **********
        end_time = time.time()
        run_time = end_time - start_time
        self._append_run_time(run_time)
        # **********
        if self.client == 'no model':
            return self.only_return_retrieved_files(separate_dict, symbol, date, ground_truth)
        elif self.client == 'gpt4o':
            return self.gpt_reply(retrieval_prompt, symbol, date, ground_truth, separate_dict)
        else:
            return self.client_reply(retrieval_prompt, symbol, date, ground_truth, separate_dict)

    def random_walk(self, symbol, data, static_data, time_dict, date, topk):
        """
        :param topk: how many documents retrieved
        :param reserve_for_event: how many documents for node itself
        :param time_dict: time vector dictionary
        :param date: target day
        :param symbol: center node
        :param data: a dataframe with recent news
        :param static_data: static data
        :return:
        """
        center = self.maper[symbol]

        data = data[data['refined_entities_len'] < 6]
        query = self.default_query(symbol, date)
        center_embedding = np.array(self._embed_text(query))
        start_day = x_month_ago(date, 1)
        time_dict = map_dates_to_linear_weights(start_day, date)

        data['l2_distance'] = data['embedding'].apply(lambda x: np.linalg.norm(x - center_embedding))
        data['l2_distance'] = self.normalize(data['l2_distance'])
        data['score_weight'] = 1.001 - data['l2_distance']
        data['time_weight'] = data['published time'].apply(lambda x: time_dict[x])
        data['weight'] = 0.5 * data['time_weight'] + 0.5 * data['score_weight']

        static_data['l2_distance'] = static_data['embedding'].apply(lambda x: np.linalg.norm(x - center_embedding))
        static_data['l2_distance'] = self.normalize(static_data['l2_distance'])
        static_data['score_weight'] = 1.001 - static_data['l2_distance']
        static_data['time_weight'] = data['time_weight'].mean()
        static_data['weight'] = 0.5 * static_data['time_weight'] + 0.5 * static_data['score_weight']

        tkg = nx.MultiGraph()
        for index, row in static_data.iterrows():
            tkg.add_edge(row['Subject'], row['Object'], label=row['uuid'], weight=row['weight'])
        for index, row in data.iterrows():
            pairs = self.create_pairs(row['refined_entities'])
            for pair in pairs:
                tkg.add_edge(pair[0], pair[1], label=row['uuid'], weight=row['weight'])
        data = pd.concat([data, static_data])  # concat static_data into data

        edge_path_container = {}
        edge_list = {}
        for i in range(self.num_rw):
            path, edge_path = self.weighted_random_walk(tkg, center, self.depth_rw)
            edge_path_id = '$$'.join([str(x['label']) for x in edge_path])
            for edge in edge_path:
                if edge['label'] in edge_list.keys():
                    edge_list[edge['label']] += 1
                else:
                    edge_list[edge['label']] = 1
            if edge_path_id in edge_path_container.keys():
                edge_path_container[edge_path_id] += 1
            else:
                edge_path_container[edge_path_id] = 1

        sorted_dictionary = dict(sorted(edge_list.items(), key=lambda item: item[1], reverse=True))
        sorted_path_dict = dict(sorted(edge_path_container.items(), key=lambda item: item[1], reverse=True))
        separate_dict = self.choose_rw_edges(sorted_dictionary, sorted_path_dict, data, tkg, topk)
        return separate_dict

    def weighted_random_walk(self, graph, start_node, num_steps, restart_threshold=0.2):
        """Perform a weighted random walk on the graph."""
        path = [start_node]
        edge_chosen = []
        current_node = start_node
        previous_node = None

        for _ in range(num_steps):
            if random.random() < restart_threshold:
                break
            else:
                neighbors = list(graph.neighbors(current_node))
                if previous_node is not None:
                    neighbors.remove(previous_node)
                if not neighbors:
                    break
                edges = [list(graph.get_edge_data(neighbor, current_node).values()) for neighbor in neighbors]
                next_index, edge = self.weighted_random_choice(edges)
                previous_node = current_node
                current_node = neighbors[next_index]
                path.append(current_node)
                edge_chosen.append(edge)

        return path, edge_chosen

    @staticmethod
    def weighted_random_choice(weights):
        total = 0
        for edges in weights:
            for edge in edges:
                total += edge['weight']
        r = random.uniform(0, total)
        upto = 0
        for i, edges in enumerate(weights):
            for edge in edges:
                if upto + edge['weight'] >= r:
                    return i, edge
                upto += edge['weight']
        print(weights)
        assert False, "Shouldn't get here"

    @staticmethod
    def normalize(values):
        min_val = np.min(values)
        max_val = np.max(values)
        return [(value - min_val) / (max_val - min_val) for value in values]

    def choose_rw_edges(self, sorted_dictionary, sorted_path_dict, data, tkg, topk):
        """Select top-k documents from random-walk edge visit counts and paths."""
        if len(sorted_dictionary) < topk:
            sub_data = data.merge(pd.DataFrame(list(sorted_dictionary.items()), columns=['uuid', 'in_rw']), on=['uuid'])
            self.graph = tkg
            sub_data = sub_data.sort_values(by=['in_rw', 'published time'], ascending=False).drop_duplicates(['url'])
            separate_dict = sub_data.to_dict(orient='records')
        else:
            retrieved_files = set()
            edge_index = 0
            while len(retrieved_files) < topk and edge_index < len(list(sorted_dictionary.keys())):
                target_edge = str(list(sorted_dictionary.keys())[edge_index])

                def helper(r_list, e):
                    for temp_i, string in enumerate(r_list):
                        if e == string:
                            return r_list[:temp_i + 1]
                    return None

                for path in sorted_path_dict.keys():
                    recover_list = path.split("$$")
                    temp_path = helper(recover_list, target_edge)
                    if temp_path is not None:
                        retrieved_files = retrieved_files | set(temp_path)
                        break
                edge_index += 1
            temp = pd.DataFrame([uuid.UUID(s) for s in list(retrieved_files)], columns=['uuid'])
            sub_data = data.merge(temp, on=['uuid'])
            separate_dict = sub_data.to_dict(orient='records')

        return separate_dict

    def choose_rw_edges_v2(self, sorted_dictionary, sorted_path_dict, data, tkg, topk):
        """Select top-k documents by edge visit count only (path-agnostic variant)."""
        if len(sorted_dictionary) < topk:
            sub_data = data.merge(pd.DataFrame(list(sorted_dictionary.items()), columns=['uuid', 'in_rw']), on=['uuid'])
            self.graph = tkg
            sub_data = sub_data.sort_values(by=['in_rw', 'published time'], ascending=False).drop_duplicates(['url'])
            separate_dict = sub_data.to_dict(orient='records')
        else:
            retrieved_files = list(sorted_dictionary.keys())[:topk]
            temp = pd.DataFrame(retrieved_files, columns=['uuid'])
            sub_data = data.merge(temp, on=['uuid'])
            separate_dict = sub_data.to_dict(orient='records')  # use closet documents
        return separate_dict
