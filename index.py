"""
智能合同风险审查与谈判辅助Agent系统
基于AutoGen框架实现多智能体协作：合同解析、思维链风险审查、谈判策略生成、跨部门辩论模拟与闭环验证。
"""

import os
import json
import re
import tempfile
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum

import autogen
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
import pypdf
from docx import Document

# ======================== 配置与数据模型 ========================
# 请设置您的OpenAI API密钥（也可通过环境变量设置）
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
LLM_CONFIG = {
    "config_list": [{"model": "gpt-4", "api_key": OPENAI_API_KEY}],
    "temperature": 0.3,
    "timeout": 120,
}

# 风险等级枚举
class RiskLevel(str, Enum):
    HIGH = "高危"
    MEDIUM = "中危"
    LOW = "低危"
    INFO = "参考"

@dataclass
class ContractMetadata:
    """合同元数据（解析Agent输出）"""
    parties: List[str]          # 签约方
    amount: Optional[str]       # 合同金额
    delivery_terms: str         # 交付节点/条件
    liability_clause: str       # 违约责任条款原文摘要
    governing_law: str          # 管辖法律/仲裁地
    confidentiality: str        # 保密义务描述

@dataclass
class RiskItem:
    """单个风险项（审查Agent输出）"""
    clause_location: str        # 条款位置或编号
    risk_description: str       # 风险描述
    reasoning_chain: List[str]  # 思维链推理步骤
    risk_level: RiskLevel       # 评估等级
    related_clauses: List[str]  # 关联条款

@dataclass
class NegotiationAdvice:
    """谈判策略输出"""
    action: str                 # 必须修改 / 建议协商 / 可接受
    suggested_text: str         # 修改建议文本
    negotiation_script: str     # 谈判话术

# ======================== 文件解析工具 ========================
def extract_text_from_file(file_path: str) -> str:
    """从PDF或Word文件中提取文本"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            text = "\n".join(page.extract_text() for page in reader.pages if page.extract_text())
    elif ext == ".docx":
        doc = Document(file_path)
        text = "\n".join(para.text for para in doc.paragraphs)
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
    return text.strip()

# ======================== 多智能体系统核心 ========================
class ContractRiskAgentSystem:
    """主控制器，协调所有Agent的工作流"""
    
    def __init__(self, llm_config: Dict = LLM_CONFIG):
        self.llm_config = llm_config
        # 创建各个专业领域的AssistantAgent
        self.parser_agent = self._create_parser_agent()
        self.reviewer_agent = self._create_reviewer_agent()
        self.negotiator_agent = self._create_negotiator_agent()
        self.sales_agent = self._create_sales_agent()
        self.legal_agent = self._create_legal_agent()
        self.orchestrator_agent = self._create_orchestrator_agent()
        
    def _create_parser_agent(self) -> AssistantAgent:
        """解析Agent：从原始合同文本提取结构化元数据"""
        system_msg = """你是一位专业的合同解析专家。你的任务是从用户提供的合同文本中准确提取以下字段并以JSON格式输出：
        - parties: 合同签署方（公司/个人名称列表）
        - amount: 合同总金额（若无则返回null）
        - delivery_terms: 交付、验收或履约节点条件（一句话概括）
        - liability_clause: 违约责任条款的原文摘录（关键句子）
        - governing_law: 管辖法律或仲裁条款
        - confidentiality: 保密义务的描述
        
        只输出JSON，不要有其他解释。"""
        return AssistantAgent(
            name="ParserAgent",
            system_message=system_msg,
            llm_config=self.llm_config,
            description="合同文本结构化解析器"
        )
    
    def _create_reviewer_agent(self) -> AssistantAgent:
        """审查Agent：长链推理（CoT）风险识别与等级评估"""
        system_msg = """你是一位顶级的合同风险审查专家。请严格遵循Chain-of-Thought分步推理：
        1. **显性风险识别**：逐条检查违约责任、赔偿上限、解约条件、延迟罚则等显性条款是否对己方不利。
        2. **关联追溯**：分析保密义务、知识产权、管辖地、不可抗力等条款与显性风险的交叉影响（例如管辖地与赔偿上限联动）。
        3. **外部知识引用**：参考司法判例趋势或法律常识，对模糊条款作不利推定。
        4. **风险等级评估**：高危（可能导致重大损失）、中危（存在明显隐患）、低危（建议优化）、参考（无实质风险）。
        
        输出格式：对于每个风险点，给出{"clause_location": "条款编号或位置", "risk_description": "风险说明", "reasoning_chain": ["步骤1", "步骤2", "步骤3"], "risk_level": "高危/中危/低危/参考", "related_clauses": ["关联条款位置"]}
        最终返回一个JSON数组。若没有风险，返回[]。"""
        return AssistantAgent(
            name="ReviewerAgent",
            system_message=system_msg,
            llm_config=self.llm_config,
            description="长链推理风险审查器"
        )
    
    def _create_negotiator_agent(self) -> AssistantAgent:
        """谈判策略Agent：根据风险生成三档修改建议与话术"""
        system_msg = """你是一位谈判策略专家。针对每个风险条目，生成三个档次的应对方案：
        - "必须修改": 底线条款，不修改可能造成重大损失，给出强硬话术和具体修改文本。
        - "建议协商": 弹性条款，争取有利条件，给出折中话术和备选表述。
        - "可接受": 仅作提示，保留原条款，给出解释话术。
        
        输出格式：对于每个风险条目，返回{"action": "必须修改/建议协商/可接受", "suggested_text": "修改后文本", "negotiation_script": "给谈判代表的话术示例"}。打包成一个JSON数组。"""
        return AssistantAgent(
            name="NegotiatorAgent",
            system_message=system_msg,
            llm_config=self.llm_config,
            description="谈判策略生成器"
        )
    
    def _create_sales_agent(self) -> AssistantAgent:
        """销售立场Agent：倾向于快速签约，接受适度风险"""
        system_msg = """你代表销售部门，核心诉求是尽快促成签约、维护客户关系、避免冗长的谈判拉锯。你可以接受中低风险，但高危风险仍需法务把关。你的发言应：
        - 强调商业机会和客户满意度
        - 质疑过于保守的修改是否会激怒对方
        - 提出折中方案（如增加额度上限、缩短付款周期交换条款）
        请用自然辩论风格说话。"""
        return AssistantAgent(
            name="SalesAgent",
            system_message=system_msg,
            llm_config=self.llm_config,
            description="销售立场辩论员"
        )
    
    def _create_legal_agent(self) -> AssistantAgent:
        """法务立场Agent：极力规避风险，防范潜在诉讼"""
        system_msg = """你代表法务部门，核心职责是控制法律风险、确保合同合规、保护公司利益。你应：
        - 坚持修改所有高危和中危风险
        - 引用法律后果（例如赔偿上限过低可能无法覆盖实际损失）
        - 反驳销售提出的“客户会不满”，强调一次诉讼的损失远超短期收益
        请用专业且坚决的语气辩论。"""
        return AssistantAgent(
            name="LegalAgent",
            system_message=system_msg,
            llm_config=self.llm_config,
            description="法务立场辩论员"
        )
    
    def _create_orchestrator_agent(self) -> AssistantAgent:
        """协调Agent：主持辩论并生成最终修订版本"""
        system_msg = """你是协调主持人，负责听取销售与法务的辩论，综合双方意见输出一个平衡“最快成交”与“最小风险”的最终合同修订版本。
        请输出包含以下部分的最终答案：
        【最终修订版本】对原始合同的逐条修改建议（条款原文 -> 修改文本）
        【妥协理由】简要说明采纳或驳回某些建议的核心理由
        保持专业、简洁。"""
        return AssistantAgent(
            name="OrchestratorAgent",
            system_message=system_msg,
            llm_config=self.llm_config,
            description="辩论协调与最终决策者"
        )
    
    def _call_agent(self, agent: AssistantAgent, message: str, context: str = "") -> str:
        """通用调用Agent并返回回复内容"""
        user_proxy = UserProxyAgent(
            name="UserProxy",
            human_input_mode="NEVER",
            llm_config=False,
            code_execution_config=False,
        )
        user_proxy.initiate_chat(agent, message=f"{context}\n\n{message}" if context else message)
        reply = user_proxy.last_message()["content"]
        return reply
    
    def parse_contract(self, raw_text: str) -> ContractMetadata:
        """步骤1：解析合同元数据"""
        response = self._call_agent(self.parser_agent, f"合同文本:\n{raw_text[:12000]}")
        # 尝试提取JSON（可能被markdown包裹）
        json_match = re.search(r"```json\n(.*?)\n```", response, re.DOTALL) or re.search(r"(\{.*\})", response, re.DOTALL)
        data = json.loads(json_match.group(1) if json_match else response)
        return ContractMetadata(
            parties=data.get("parties", []),
            amount=data.get("amount"),
            delivery_terms=data.get("delivery_terms", ""),
            liability_clause=data.get("liability_clause", ""),
            governing_law=data.get("governing_law", ""),
            confidentiality=data.get("confidentiality", ""),
        )
    
    def review_risks(self, raw_text: str, metadata: ContractMetadata) -> List[RiskItem]:
        """步骤2：长链推理风险审查"""
        prompt = f"""原始合同文本:\n{raw_text[:12000]}\n\n解析出的元数据:\n{json.dumps(asdict(metadata), indent=2)}
        请输出风险审查结果（JSON数组）。"""
        response = self._call_agent(self.reviewer_agent, prompt)
        json_match = re.search(r"```json\n(.*?)\n```", response, re.DOTALL) or re.search(r"(\[.*\])", response, re.DOTALL)
        risks_data = json.loads(json_match.group(1) if json_match else response)
        return [RiskItem(
            clause_location=r.get("clause_location", ""),
            risk_description=r.get("risk_description", ""),
            reasoning_chain=r.get("reasoning_chain", []),
            risk_level=RiskLevel(r.get("risk_level", "参考")),
            related_clauses=r.get("related_clauses", [])
        ) for r in risks_data]
    
    def generate_strategies(self, risks: List[RiskItem]) -> List[NegotiationAdvice]:
        """步骤3：谈判策略生成"""
        prompt = f"风险列表:\n{json.dumps([asdict(r) for r in risks], indent=2)}\n请生成三档修改建议与话术（JSON数组）。"
        response = self._call_agent(self.negotiator_agent, prompt)
        json_match = re.search(r"```json\n(.*?)\n```", response, re.DOTALL) or re.search(r"(\[.*\])", response, re.DOTALL)
        advices_data = json.loads(json_match.group(1) if json_match else response)
        return [NegotiationAdvice(**a) for a in advices_data]
    
    def coordinate_debate(self, original_text: str, strategies: List[NegotiationAdvice]) -> str:
        """步骤4：协调Agent主持销售 vs 法务辩论，输出最终修订版本"""
        # 构建辩论初始信息
        strategies_summary = "\n".join([f"- {s.action}: {s.suggested_text[:100]}..." for s in strategies])
        context = f"原始合同关键条款摘要：\n{original_text[:2000]}\n\n初步修改建议（三档）：\n{strategies_summary}\n\现在销售与法务开始辩论。"
        
        # 群聊：三个Agent（销售、法务、协调）自动多轮对话
        groupchat = GroupChat(
            agents=[self.sales_agent, self.legal_agent, self.orchestrator_agent],
            messages=[],
            max_round=8,
            speaker_selection_method="round_robin",  # 轮流发言，保证辩论充分
            allow_repeat_speaker=False
        )
        manager = GroupChatManager(groupchat=groupchat, llm_config=self.llm_config)
        # 启动聊天，由协调Agent作最终陈述
        user_proxy = UserProxyAgent(name="Init", human_input_mode="NEVER", code_execution_config=False)
        user_proxy.initiate_chat(manager, message=f"【启动辩论】{context}\n请销售Agent先发言。")
        # 获取协调Agent的最后一条消息作为最终修订版本
        final_reply = self.orchestrator_agent.last_message()["content"]
        return final_reply
    
    def closed_loop_validation(self, original_text: str, final_version: str) -> Dict[str, Any]:
        """步骤5：闭环验证——单元测试及风险评分报告"""
        # 简单验证：检查修改后的合同是否仍包含必要核心条款（主体、金额、交付）
        def extract_key_elements(text: str) -> set:
            # 简易正则获取关键术语
            terms = ["赔偿", "违约责任", "保密", "支付", "交付", "管辖"]
            found = {term for term in terms if re.search(term, text, re.IGNORECASE)}
            return found
        
        original_keys = extract_key_elements(original_text)
        final_keys = extract_key_elements(final_version)
        missing_keys = original_keys - final_keys
        
        # 风险评分 : 基于原有风险条目数、修改采纳程度等，生成0-100分（分数越高风险越低）
        # 此处模拟评分逻辑，实际可结合LLM评估
        risk_score = 85 - len(missing_keys) * 5
        risk_score = max(0, min(100, risk_score))
        
        report = {
            "一致性检查": {
                "原有核心术语": list(original_keys),
                "修订后保留术语": list(final_keys),
                "缺失术语": list(missing_keys),
                "一致性通过": len(missing_keys) == 0
            },
            "风险评分": risk_score,
            "评分等级": "低风险" if risk_score >= 80 else "中风险" if risk_score >= 50 else "高风险",
            "建议": "合同修订基本完整，可直接用于谈判" if risk_score >= 80 else "请重新审查缺失条款"
        }
        return report
    
    def process_contract(self, file_path: str) -> Dict[str, Any]:
        """完整处理流程入口"""
        print("📄 读取合同文件...")
        raw_text = extract_text_from_file(file_path)
        
        print("🔍 解析Agent：提取关键字段...")
        metadata = self.parse_contract(raw_text)
        print(f"   签约方: {metadata.parties}, 金额: {metadata.amount}")
        
        print("🧠 审查Agent：长链推理风险审查（CoT）...")
        risks = self.review_risks(raw_text, metadata)
        print(f"   发现 {len(risks)} 项风险")
        
        print("💼 谈判策略Agent：生成三档建议与话术...")
        strategies = self.generate_strategies(risks)
        print(f"   生成 {len(strategies)} 条应对策略")
        
        print("⚖️  协调Agent：模拟销售 vs 法务辩论...")
        final_revision = self.coordinate_debate(raw_text, strategies)
        print("   辩论结束，最终修订版本已生成")
        
        print("🔄 闭环验证：执行一致性检查并生成风险评分报告...")
        validation_report = self.closed_loop_validation(raw_text, final_revision)
        
        # 组装最终输出
        result = {
            "原始合同摘要": raw_text[:500] + "...",
            "解析元数据": asdict(metadata),
            "风险项列表": [asdict(r) for r in risks],
            "谈判策略": [asdict(s) for s in strategies],
            "最终修订版本": final_revision,
            "闭环验证报告": validation_report
        }
        return result


# ======================== 演示与测试 ========================
if __name__ == "__main__":
    # 创建示例合同（模拟一份采购合同文本）
    sample_contract_text = """
    采购合同
    买方：XX科技有限公司
    卖方：YY供应链有限公司
    合同金额：500,000元
    交付条款：卖方应于合同签订后30日内完成交货。
    违约责任：任何一方违约，违约金不超过合同总金额的10%。
    保密义务：双方应对合同内容保密，违反保密义务需赔偿实际损失。
    管辖法律：本合同适用中华人民共和国法律，争议由卖方所在地法院管辖。
    其他约定：无。
    """
    # 保存为临时文件进行测试
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(sample_contract_text)
        temp_path = f.name
    
    try:
        # 初始化系统（确认已设置OPENAI_API_KEY）
        if OPENAI_API_KEY == "your-api-key-here":
            print("❌ 请先设置有效的OPENAI_API_KEY环境变量或修改代码中的密钥")
        else:
            system = ContractRiskAgentSystem()
            result = system.process_contract(temp_path)
            
            # 打印输出报告
            print("\n" + "="*80)
            print("📊 智能合同审查最终报告")
            print("="*80)
            print(f"解析元数据: {json.dumps(result['解析元数据'], indent=2, ensure_ascii=False)}")
            print(f"\n风险项数量: {len(result['风险项列表'])}")
            for idx, risk in enumerate(result['风险项列表'], 1):
                print(f"\n风险{idx}: {risk['risk_description']} [等级:{risk['risk_level']}]")
                print(f"  推理链: {' -> '.join(risk['reasoning_chain'])}")
            print(f"\n谈判策略示例: {result['谈判策略'][0] if result['谈判策略'] else '无'}")
            print(f"\n最终修订版本(节选):\n{result['最终修订版本'][:800]}...")
            print(f"\n闭环验证报告: {json.dumps(result['闭环验证报告'], indent=2, ensure_ascii=False)}")
    finally:
        os.unlink(temp_path)