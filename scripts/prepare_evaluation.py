"""Freeze independently rewritten queries with explicit source-document anchors."""
import hashlib,json
from app.retrieval import ROOT,read_jsonl

# Each question is newly written, rather than copied from its source title.
# Anchors are known relevant documents, not an exhaustive judgment of every QA in the corpus.
CASES=[
(1,'表单输入包含引号时，为什么绑定 SQL 参数仍能保持原查询结构？'),
(4,'TLS 心跳报文为何曾经泄露进程内存，Heartbleed 的根因在哪里？'),
(5,'Bash 如何因为环境变量里的函数定义而执行额外命令？'),
(6,'为什么日志字符串中的 JNDI 查找可能触发远程代码执行？'),
(9,'文件检查通过到实际使用之间被替换，这属于哪种竞态风险？'),
(10,'Dirty COW 是利用 Linux 哪个写时复制竞争条件完成权限提升的？'),
(11,'下载接口直接拼接用户文件名时，目录跨越风险从哪里产生？'),
(12,'程序把外部参数拼进 shell 命令，代码和数据为什么会混在一起？'),
(13,'为什么反序列化来自外部的对象可能触发危险调用链？'),
(15,'ELF 动态链接通过 GOT 和 PLT 怎样定位外部函数？'),
(16,'glibc 分配器中一个堆块的头部和用户区是怎样组织的？'),
(24,'用 YARA 识别样本时，规则的字符串段和条件段分别负责什么？'),
(25,'分析 PE 样本时，导入函数列表能揭示哪些潜在行为？'),
(26,'PE 节区名称和权限异常能够提示哪些可疑情况？'),
(27,'为什么 PE 节区的高熵可能与加壳或加密有关？'),
(30,'不运行恶意程序，仅看可打印字符串可以提取哪些线索？'),
(31,'恶意二进制残留的 PDB 调试路径能提供哪些取证线索？'),
(32,'Windows 可执行文件的 Rich Header 对分析编译工具链有什么帮助？'),
(38,'程序把一种对象当成另一种对象来访问，为什么可能破坏内存安全？'),
(39,'JavaScript 合并外部对象时，原型链属性被污染会造成什么风险？'),
(40,'后端替用户访问 URL 时，为何可能被借道访问内网服务？'),
(44,'启用位置无关可执行文件之后，攻击者为什么还需要地址信息？'),
(45,'Follina 漏洞中 MSDT 协议处理怎样成为执行入口？'),
(47,'CurveBall 事件中椭圆曲线参数检查失误如何影响证书可信性？'),
(51,'HTTP/2 快速重置流为何能消耗服务器资源？'),
(53,'ARM 与 x86-64 在参数传递和返回值约定上有哪些差异？'),
(54,'从二进制静态特征中可以如何识别自定义网络通信协议？'),
(55,'PE 文件最后一个节区之后还存在附加数据，这部分有什么分析价值？'),
(58,'Linux x86-64 的 System V ABI 用哪些寄存器传递函数参数？'),
(59,'逆向 C++ 二进制时，怎么通过虚函数表识别类和虚调用？'),
(60,'AFL 怎样借助覆盖率反馈选择值得继续变异的测试输入？'),
(63,'堆喷射为什么要反复分配相似内容以提高地址命中的概率？'),
(64,'格式化输出函数把用户输入当作格式串会带来什么内存风险？'),
(65,'有符号数与无符号数混用为什么会绕过边界检查？'),
(69,'PHP 对象恢复过程中，哪些魔术方法可能自动触发调用？'),
(73,'Authenticode 通过哪些步骤验证 PE 文件的签名和完整性？'),
(76,'攻击者怎样利用缓存键与实际响应不一致污染 Web 缓存？'),
(77,'审计 Linux 的 suid 或 sgid 程序时，应重点检查哪些权限边界？'),
(78,'Rust 和 Go 的内存安全机制怎样减少 C/C++ 中常见的漏洞类型？'),
(79,'分析 macOS 或 iOS 恶意程序时，Mach-O 有哪些值得关注的结构？')]

def prepare():
    source=ROOT/'data/processed/train.jsonl';rows=read_jsonl(source);cases=[]
    for i,(index,query) in enumerate(CASES):
        row=rows[index]
        assert query!=row['question']
        cases.append({'id':f'anchor-{i+1:03d}','split':'dev' if i%3==0 else 'test','query':query,
            'relevant_doc_ids':[row['id']],'source_question':row['question'],'reference_answer':row['answer'],
            'annotation':'independently rewritten question; one source-document relevance anchor'})
    out=ROOT/'evaluation';out.mkdir(exist_ok=True)
    payload=''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases)
    (out/'retrieval-anchors.jsonl').write_text(payload,encoding='utf-8',newline='\n')
    manifest={'cases':len(cases),'dev':sum(c['split']=='dev' for c in cases),'test':sum(c['split']=='test' for c in cases),
        'sha256':hashlib.sha256(payload.encode()).hexdigest(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'scope':'Known-positive source-document retrieval; not exhaustive relevance annotation or QA accuracy',
        'sft_excluded_doc_ids':sorted({r for c in cases for r in c['relevant_doc_ids']})}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k!='sft_excluded_doc_ids'},ensure_ascii=False))

if __name__=='__main__':prepare()
