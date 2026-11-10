from openai import OpenAI, AzureOpenAI
import os, time, json, re

def format_messages(messages, variables={}):
    last_user_msg = [msg for msg in messages if msg["role"] == "user"][-1]

    for k, v in variables.items():
        key_string = f"[[{k}]]"
        if key_string not in last_user_msg["content"]:
            print(f"[prompt] Key {k} not found in prompt; effectively ignored")
        assert type(v) == str, f"[prompt] Variable {k} is not a string"
        last_user_msg["content"] = last_user_msg["content"].replace(key_string, v)

    # find all the keys that are still in the prompt using regex [[STR]] where STR is alnum witout space
    keys_still_in_prompt = re.findall(r"\[\[([^\]]+)\]\]", last_user_msg["content"])
    if len(keys_still_in_prompt) > 0:
        print(f"[prompt] The following keys were not replaced: {keys_still_in_prompt}")

    return messages

class OpenAI_Model:
    def __init__(self):
        if "AZURE_OPENAI_API_KEY" in os.environ and "AZURE_OPENAI_ENDPOINT" in os.environ:
            self.client = AzureOpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"], azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"], api_version="2024-10-01-preview")
        elif "OPENAI_API_KEY" in os.environ:
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        else:
            self.client = None # only local models (LOCAL_MODELS) can be used

        # Optional OpenAI-compatible local server (e.g. vLLM) for models listed in LOCAL_MODELS
        self.local_models = set(m.strip() for m in os.environ.get("LOCAL_MODELS", "").split(",") if m.strip())
        self.local_client = None
        if "LOCAL_OPENAI_BASE_URL" in os.environ:
            self.local_client = OpenAI(base_url=os.environ["LOCAL_OPENAI_BASE_URL"], api_key=os.environ.get("LOCAL_OPENAI_API_KEY", "EMPTY"))

        # Amazon Bedrock (Converse API) for models named "bedrock/<model-or-inference-profile-id>"
        self.bedrock_clients = {}
        self._warned_prices = set()
        import threading
        self._route_lock = threading.Lock()
        self._route_counter = {}

    @staticmethod
    def _parse_bedrock(model):
        # "bedrock/<model-id>" uses BEDROCK_REGION; "bedrock/<region>/<model-id>" pins a region (e.g. us-east-1 for Llama)
        rest = model[len("bedrock/"):]
        if "/" in rest:
            region, model_id = rest.split("/", 1)
        else:
            region, model_id = os.environ.get("BEDROCK_REGION", "ap-northeast-1"), rest
        return region, model_id

    def _bedrock(self, region):
        if region not in self.bedrock_clients:
            import boto3
            from botocore.config import Config
            self.bedrock_clients[region] = boto3.Session(profile_name=os.environ.get("BEDROCK_PROFILE")).client(
                "bedrock-runtime", region_name=region,
                config=Config(read_timeout=180, connect_timeout=20, retries={"max_attempts": 2, "mode": "standard"}, max_pool_connections=32))
        return self.bedrock_clients[region]

    def _next_route(self, model_id, n):
        # round-robin start route per model (thread-safe)
        with self._route_lock:
            i = self._route_counter.get(model_id, 0)
            self._route_counter[model_id] = i + 1
        return i % n

    def is_local(self, model):
        return model in self.local_models

    def _client_for(self, model):
        if self.is_local(model):
            assert self.local_client is not None, f"Model {model} is in LOCAL_MODELS but LOCAL_OPENAI_BASE_URL is not set"
            return self.local_client
        assert self.client is not None, f"Model {model} is not in LOCAL_MODELS and no OPENAI_API_KEY / AZURE_OPENAI_* is set"
        return self.client

    def cost_calculator(self, model, usage, is_batch_model=False):
        if self.is_local(model):
            return 0.0
        is_finetuned, base_model = False, model
        if model.startswith("ft:gpt"):
            is_finetuned = True
            base_model = model.split(":")[1]

        prompt_tokens = usage['prompt_tokens']
        prompt_tokens_cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
        prompt_tokens_non_cached = prompt_tokens - prompt_tokens_cached

        completion_tokens = usage['completion_tokens']
        if base_model.startswith("gpt-4o-mini"):
            if is_finetuned:
                inp_token_cost, out_token_cost = 0.0003, 0.00015
            else:
                inp_token_cost, out_token_cost = 0.00015, 0.0006
        elif base_model.startswith("gpt-4o"):
            if is_finetuned:
                inp_token_cost, out_token_cost = 0.00375, 0.015
            else:
                inp_token_cost, out_token_cost = 0.0025, 0.01
        elif base_model.startswith("gpt-3.5-turbo"):
            inp_token_cost, out_token_cost = 0.0005, 0.0015
        elif base_model.startswith("o1-mini"):
            inp_token_cost, out_token_cost = 0.003, 0.012
        elif base_model.startswith("gpt-4.5-preview"):
            inp_token_cost, out_token_cost = 0.075, 0.150
        elif base_model.startswith("o1-preview") or base_model == "o1":
            inp_token_cost, out_token_cost = 0.015, 0.06
        else:
            raise Exception(f"Model {model} pricing unknown, please add")

        cache_discount = 0.5 # cached tokens are half the price
        batch_discount = 0.5 # batch API is half the price
        total_usd = ((prompt_tokens_non_cached + prompt_tokens_cached * cache_discount) / 1000) * inp_token_cost + (completion_tokens / 1000) * out_token_cost
        if is_batch_model:
            total_usd *= batch_discount

        return total_usd

    def generate(self, messages, model="gpt-4o-mini", timeout=30, max_retries=3, temperature=1.0, is_json=False, return_metadata=False, max_tokens=None, variables={}):
        kwargs = {}
        if is_json:
            kwargs["response_format"] = { "type": "json_object" }
        if self.is_local(model) and os.environ.get("LOCAL_REASONING_EFFORT"):
            kwargs["reasoning_effort"] = os.environ["LOCAL_REASONING_EFFORT"] # Ollama: "none" disables thinking
        N = 0

        messages = format_messages(messages, variables)

        # o1- models do not support system message. If the first message is a system message, and the second message is a user message, then prepend the user message with the system message.
        if model.startswith("o1") and len(messages) > 1 and messages[0]["role"] == "system" and messages[1]["role"] == "user":
            system_message = messages[0]["content"]
            messages[1]["content"] = f"System Message: {system_message}\n{messages[1]['content']}"
            messages = messages[1:]

        if model.startswith("bedrock/"):
            return self._generate_bedrock(messages, model, max_retries=max_retries, temperature=temperature, is_json=is_json, return_metadata=return_metadata, max_tokens=max_tokens)

        while True:
            try:
                response = self._client_for(model).chat.completions.create(model=model, messages=messages, timeout=timeout, max_completion_tokens=max_tokens, temperature=temperature, **kwargs)
                break
            except Exception as e:
                N += 1
                print(f"[model_openai] Error calling {model} (attempt {N}/{max_retries}): {type(e).__name__}: {e}")
                if N >= max_retries:
                    raise Exception(f"Failed to get response from {model}: {type(e).__name__}: {e}") from e
                else:
                    time.sleep(4)

        response = response.to_dict()
        usage = response['usage']
        response_text = response["choices"][0]["message"]["content"]
        total_usd = self.cost_calculator(model, usage)
        prompt_tokens_cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0

        if not return_metadata:
            return response_text
        return {"message": response_text, "total_tokens": usage['total_tokens'], "prompt_tokens": usage['prompt_tokens'], "prompt_tokens_cached": prompt_tokens_cached, "completion_tokens": usage['completion_tokens'], "total_usd": total_usd}

    # USD per 1M tokens (input, output). Haiku 4.5 = Anthropic list price; Qwen3-235B is APPROXIMATE, verify on aws.amazon.com/bedrock/pricing
    BEDROCK_PRICES = {
        "anthropic.claude-haiku-4-5": (1.0, 5.0),
        "anthropic.claude-sonnet-4-6": (3.0, 15.0),
        "qwen.qwen3-235b-a22b-2507": (0.22, 0.88),
        "meta.llama3-1-8b-instruct": (0.22, 0.22),   # APPROXIMATE, verify
        "meta.llama3-1-70b-instruct": (0.72, 0.72),  # APPROXIMATE, verify
        "meta.llama3-3-70b-instruct": (0.72, 0.72),  # APPROXIMATE, verify
    }

    def bedrock_cost(self, model, input_tokens, output_tokens):
        model_id = self._parse_bedrock(model)[1]
        for key, (p_in, p_out) in self.BEDROCK_PRICES.items():
            if key in model_id:
                return (input_tokens * p_in + output_tokens * p_out) / 1e6
        if model_id not in self._warned_prices:
            self._warned_prices.add(model_id)
            print(f"[model_openai] No price for {model_id}; logging cost_usd=0. Add it to BEDROCK_PRICES.")
        return 0.0

    @staticmethod
    def _extract_json_text(text):
        # Converse has no JSON mode: strip ```json fences / surrounding prose and keep the outermost {...}
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return text[start:end+1]
        return text

    def _generate_bedrock(self, messages, model, max_retries=3, temperature=1.0, is_json=False, return_metadata=False, max_tokens=None):
        region, model_id = self._parse_bedrock(model)
        system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
        conv = []
        for m in messages:
            if m["role"] == "system":
                continue
            if conv and conv[-1]["role"] == m["role"]: # Converse requires alternating roles
                conv[-1]["content"][0]["text"] += "\n\n" + m["content"]
            else:
                conv.append({"role": m["role"], "content": [{"text": m["content"]}]})
        kwargs = {"modelId": model_id, "messages": conv, "inferenceConfig": {"temperature": temperature, "maxTokens": max_tokens or 2000}}
        if system:
            kwargs["system"] = system

        # Extra routes to the SAME weights (other regions / inference profiles), each with its own quota.
        # BEDROCK_EXTRA_ROUTES="<model_id>=<region>/<id>|<region>/<id>;<model_id2>=..." ; the logged model name is unchanged.
        routes = [(region, model_id)]
        for spec in os.environ.get("BEDROCK_EXTRA_ROUTES", "").split(";"):
            if "=" in spec and spec.split("=", 1)[0].strip() == model_id:
                routes += [tuple(r.strip().split("/", 1)) for r in spec.split("=", 1)[1].split("|") if "/" in r]
        start = self._next_route(model_id, len(routes))

        N, throttled, k = 0, 0, 0
        while True:
            reg, mid = routes[(start + k) % len(routes)]
            try:
                response = self._bedrock(reg).converse(**{**kwargs, "modelId": mid})
                text = "".join(b["text"] for b in response["output"]["message"]["content"] if "text" in b)
                if is_json:
                    text = self._extract_json_text(text)
                    json.loads(text) # validate; retry on malformed JSON
                break
            except Exception as e:
                k += 1
                if "Throttling" in type(e).__name__ or "Throttling" in str(e) or "Too many requests" in str(e):
                    # try the next route right away; back off only after every route was throttled
                    throttled += 1
                    if throttled >= 12 * len(routes):
                        raise Exception(f"Failed to get response from {model}: throttled on all routes: {e}") from e
                    if throttled % len(routes) == 0:
                        time.sleep(min(60, 5 * 2 ** (throttled // len(routes) - 1)))
                    continue
                N += 1
                print(f"[model_openai] Error calling {model} via {reg}/{mid} (attempt {N}/{max_retries}): {type(e).__name__}: {e}")
                if N >= max_retries:
                    raise Exception(f"Failed to get response from {model}: {type(e).__name__}: {e}") from e
                time.sleep(4)

        usage = response.get("usage", {})
        inp, out = usage.get("inputTokens", 0), usage.get("outputTokens", 0)
        if not return_metadata:
            return text
        return {"message": text, "total_tokens": inp + out, "prompt_tokens": inp, "prompt_tokens_cached": usage.get("cacheReadInputTokens", 0) or 0, "completion_tokens": out, "total_usd": self.bedrock_cost(model, inp, out)}

    def generate_json(self, messages, model="gpt-4o-mini", **kwargs):
        response = self.generate(messages, model, is_json=True, **kwargs)
        response["message"] = json.loads(response["message"])
        return response


model = OpenAI_Model()
generate = model.generate
generate_json = model.generate_json





if __name__ == "__main__":
    messages = [
        {"role": "user", "content": "Humor is a way to make people laugh. Tell me a joke about UC Berkeley."},
        {"role": "assistant", "content": '{"joke": '}
    ]

    model = "gpt-4o"
    response = generate(messages, model=model, return_metadata=True)
    
    print(response)

    # batch_id = client.generate_w_delay(messages, model="gpt-4o-mini")
    # print(batch_id)
