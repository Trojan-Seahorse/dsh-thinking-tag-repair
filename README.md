# dsh-thinking-tag-repair

对自定义模型服务商输出中的思考标签做流式修复：当 provider 把思考内容放进可见 `content` 通道并用 `<thinking>…</thinking>` 包裹（含缺少 `>`、缺少闭合标签、重复闭合标签等畸形形式）时，本插件在 `llm/stream` 瀑布中把这段内容改回 reasoning 块并从正文中剥离标签。

## 行为

- 仅作用于配置的 provider/model。插件自带的默认配置是 `providers: [vpcc]`（覆盖 vpcc 的所有模型），可用 `models` 限定到具体模型；两者都留空时对所有路由生效。
- 流式处理：以普通字符（不是 `<`）开头的文本不增加判定等待；以 `<` 开头或带前导空白的文本块会等待到能判定是否思考标签为止（纯空白文本块会等到块结束或下一个块开始）。闭合标签跨分片时同样保持原顺序。
- 处理以下形态：
  - `reasoning: " "` + `text: "<thinking>…</thinking>"`（参考会话中的主要形态）→ 合并为一个 reasoning 块；
  - 没有 reasoning 通道、正文直接以 `<thinking>` 开头；
  - 起始标签损坏为 `<thinkingThe codex…`（缺少 `>`）；
  - 闭合标签缺失、重复（`</thinking></thinking>`）；
  - 思考在 `reasoning_content` 与 `content` 之间被网关中途切开（`<thinking>` 在 reasoning，剩余部分在 content，以 `</thinking>` 结束）→ 合并回同一个 reasoning 块；
  - 闭合标签后还有正常回答文本时，文本保留为普通 text 块；闭合标签后若出现非思考类原始标记（例如 vpcc 偶尔输出的 `<tool calls>…</tool calls>` XML），不会被清理，仍原样显示在正文中。
- 同步重映射 `finish.replayState.blocks`，使 converted reasoning 块带有 `thinkingSignature: "reasoning_content"`，保存的会话仍可回放；无法对齐时丢弃 replayState 让 DSH 走 provider-neutral 降级。

## 配置与关闭

- 不需要手动配置：安装并启用后对 vpcc 生效。
- 关闭：打开 **Plugins**（插件）页，找到 **Thinking tag repair**（思考标签修复），关闭 bundle 或插件行的开关；也可以在 profile 的 `cordis.patch.yml` 中禁用该行。
- 限定范围（例如只针对 `sn-deepseek-v4-1-flash-1214`）：在 `$DSH_HOME/profiles/<profile>/cordis.patch.yml` 中加入以下条目；profile 层会覆盖插件包内默认 config 的整个 config，所以要把两个字段都写上：

```yaml
- id: llm-thinking-tag-repair
  config:
    providers:
      - vpcc
    models:
      - sn-deepseek-v4-1-flash-1214
```

- 本插件是 Host-only，没有独立设置页；`providers`/`models` 只能通过上述 YAML 调整，也可使用仓库中的 `cordis.patch.yml` 默认值重新安装。

## 局限性

- 只识别 **文本块开头**（可有前导空白）的思考标签；正文中间出现的 `<thinking>` 字面量不会改写。
- 这是对非规范输出的词法容错：如果模型合法地把字面量 `<thinking>…</thinking>`（可有前导空白）放在回答文本块的开头而不是用作思考，该块会被整体移入思考区，正文甚至可能为空。这与请求是否在讲解标签无关。需要时通过 `providers`/`models` 缩小范围或关闭插件。
- 闭合标签之后的内容一律按普通文本处理（含缺失闭合标签时整块都按思考处理）。
- 不修改上游 vpcc 行为，也不改变请求参数。

## 实现

- `index.js`：`apply(ctx, config)` 注册 `llm/stream` 监听器并做 provider/model 过滤。
- `transformer.js`：无外部依赖的流式状态机与导出函数。
- `test/transformer.test.mjs`：`node --test` 单元测试（18 项）。

安装：`plugin_manager` `install_bundle` 指向本目录，或在 **Plugins** 中 **Add plugin** 添加本地目录。
