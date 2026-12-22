//! Zero-overhead GPU Token-Bitmask JSON & JSON-Schema constrained decoding engine.
//!
//! Pre-indexes the model's byte-level vocabulary into a flat [`VocabByteTrie`] once at server
//! startup and compiles OpenAI `response_format` (`json_object` or `json_schema`) into a
//! deterministic/NFA byte-level pushdown automaton ([`CompiledJsonSchema`]). At each decode step
//! (and across multi-token `DFlash-2` speculative draft chains), the trie DFS intersects outgoing
//! vocabulary byte paths with valid schema transitions and memoizes the resulting `[u32; ceil(V/32)]`
//! (`~25.3 KB` for `V = 202,752`) bitmask for direct L2-resident masking inside `glm_argmax_kernel`.
#![cfg_attr(target_os = "macos", allow(dead_code))]

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, RwLock};

use loopy_gguf::Tokenizer;
use serde_json::Value;

const MAX_BRANCHES: usize = 96;
const DEFAULT_MAX_ARRAY_ITEMS: u32 = 64;
const MAX_MEMO_STATES: usize = 4096;
const MAX_SCHEMA_CACHE_ENTRIES: usize = 256;

#[inline]
fn is_pure_json_string_token(raw: &[u8]) -> bool {
    if raw.is_empty() {
        return false;
    }
    for &b in raw {
        if b < 0x20 || b == b'"' || b == b'\\' || b == 0x7F {
            return false;
        }
    }
    std::str::from_utf8(raw).is_ok()
}

#[derive(Default, Clone)]
struct TrieNode {
    edges: Vec<(u8, u32)>,
    terminal_tokens: Vec<u32>,
    has_non_pure_str: bool,
}

/// Flat byte-trie over all non-special text tokens in `[0 .. vocab_size)`, plus shared
/// server-wide `CompiledJsonSchema` cache so all concurrent slots share warm bitmask memo tables.
pub struct VocabByteTrie {
    nodes: Vec<TrieNode>,
    token_bytes: Vec<Box<[u8]>>,
    stop_ids: Vec<u32>,
    mask_words: usize,
    eos_only_mask: Arc<Vec<u32>>,
    pure_str_1plus_mask: Vec<u32>,
    any_object_schema: Arc<CompiledJsonSchema>,
    schema_cache: RwLock<HashMap<String, Arc<CompiledJsonSchema>>>,
}

impl VocabByteTrie {
    pub fn build(tokenizer: &Tokenizer, vocab_size: usize, stop_ids: &[u32]) -> Self {
        let limit = vocab_size.max(tokenizer.vocab_size());
        let mask_words = limit.div_ceil(32);
        let stop_set: HashSet<u32> = stop_ids.iter().copied().collect();
        let mut nodes = vec![TrieNode::default()];
        let mut token_bytes = vec![Box::<[u8]>::default(); limit];
        let mut pure_str_1plus_mask = vec![0u32; mask_words];

        let tok_count = tokenizer.vocab_size().min(limit);
        for id in 0..(tok_count as u32) {
            if stop_set.contains(&id) || tokenizer.is_special_token(id) {
                continue;
            }
            let raw = tokenizer.token_to_bytes(id, true);
            if raw.is_empty() || raw.contains(&0u8) {
                continue;
            }
            let pure_str = is_pure_json_string_token(&raw);
            if pure_str {
                pure_str_1plus_mask[(id as usize) >> 5] |= 1u32 << (id & 31);
            }
            let mut cur = 0usize;
            if !pure_str {
                nodes[0].has_non_pure_str = true;
            }
            for &b in &raw {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let new_idx = nodes.len() as u32;
                        nodes.push(TrieNode::default());
                        nodes[cur].edges.insert(pos, (b, new_idx));
                        new_idx as usize
                    }
                };
                cur = next;
                if !pure_str {
                    nodes[cur].has_non_pure_str = true;
                }
            }
            nodes[cur].terminal_tokens.push(id);
            token_bytes[id as usize] = raw.into_boxed_slice();
        }

        let mut eos_mask = vec![0u32; mask_words];
        for &sid in stop_ids {
            if (sid as usize) < limit {
                eos_mask[(sid as usize) >> 5] |= 1u32 << (sid & 31);
            }
        }
        if stop_ids.is_empty() && tokenizer.eos_token_id() < limit as u32 {
            let sid = tokenizer.eos_token_id();
            eos_mask[(sid as usize) >> 5] |= 1u32 << (sid & 31);
        }

        Self {
            nodes,
            token_bytes,
            stop_ids: stop_ids.to_vec(),
            mask_words,
            eos_only_mask: Arc::new(eos_mask),
            pure_str_1plus_mask,
            any_object_schema: Arc::new(CompiledJsonSchema::any_json_object()),
            schema_cache: RwLock::new(HashMap::new()),
        }
    }

    #[inline]
    pub fn any_json_object_schema(&self) -> Arc<CompiledJsonSchema> {
        Arc::clone(&self.any_object_schema)
    }

    pub fn get_or_compile_schema(&self, schema_obj: &Value) -> Result<Arc<CompiledJsonSchema>, String> {
        let key = serde_json::to_string(schema_obj).unwrap_or_default();
        if !key.is_empty() {
            if let Ok(guard) = self.schema_cache.read() {
                if let Some(hit) = guard.get(&key) {
                    return Ok(Arc::clone(hit));
                }
            }
        }
        let compiled = Arc::new(CompiledJsonSchema::from_response_format_schema(schema_obj)?);
        if !key.is_empty() {
            if let Ok(mut guard) = self.schema_cache.write() {
                if guard.len() >= MAX_SCHEMA_CACHE_ENTRIES {
                    guard.clear();
                }
                guard.insert(key, Arc::clone(&compiled));
            }
        }
        Ok(compiled)
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.token_bytes
            .get(id as usize)
            .map(|b| b.as_ref())
            .unwrap_or(&[])
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }
}

#[derive(Clone, Debug)]
pub struct ObjectProp {
    pub key_literal: Vec<u8>, // `"key":`
    pub value_node: usize,
}

#[derive(Clone, Debug)]
pub enum SchemaOp {
    AnyValue,
    AnyObject,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        min_len: u32,
        max_len: u32,
    },
    Literal(Vec<u8>),
    AnyOf(Vec<usize>),
    Array {
        item_node: usize,
        min_items: u32,
        max_items: u32,
    },
    StrictObject {
        props: Vec<ObjectProp>,
        req_mask: u64,
        allow_additional: bool,
    },
}

/// Compiled JSON / JSON-Schema pushdown grammar with thread-safe bitmask memoization.
pub struct CompiledJsonSchema {
    ops: Vec<SchemaOp>,
    root: usize,
    memo: RwLock<HashMap<u64, Arc<Vec<u32>>>>,
}

struct SchemaCompiler<'a> {
    root_doc: &'a Value,
    ops: Vec<SchemaOp>,
    ref_active: HashSet<String>,
}

impl<'a> SchemaCompiler<'a> {
    fn new(doc: &'a Value) -> Self {
        Self {
            root_doc: doc,
            ops: Vec::new(),
            ref_active: HashSet::new(),
        }
    }

    fn push(&mut self, op: SchemaOp) -> usize {
        let id = self.ops.len();
        self.ops.push(op);
        id
    }

    fn resolve_ref(&self, r: &str) -> Option<&'a Value> {
        let path = r.strip_prefix("#/")?;
        let mut cur = self.root_doc;
        for seg in path.split('/') {
            let unescaped = seg.replace("~1", "/").replace("~0", "~");
            cur = cur.get(&unescaped)?;
        }
        Some(cur)
    }

    fn compile_node(&mut self, v: &'a Value) -> Result<usize, String> {
        let Some(obj) = v.as_object() else {
            if v.as_bool() == Some(true) {
                return Ok(self.push(SchemaOp::AnyValue));
            }
            return Err("JSON Schema node must be an object or `true`".to_string());
        };

        if let Some(r_str) = obj.get("$ref").and_then(Value::as_str) {
            if self.ref_active.contains(r_str) {
                // Break recursive schema cycles gracefully with `AnyValue`.
                return Ok(self.push(SchemaOp::AnyValue));
            }
            let target = self
                .resolve_ref(r_str)
                .ok_or_else(|| format!("Unresolvable JSON Schema $ref: {r_str}"))?;
            self.ref_active.insert(r_str.to_string());
            let id = self.compile_node(target)?;
            self.ref_active.remove(r_str);
            return Ok(id);
        }

        if let Some(const_val) = obj.get("const") {
            let lit = serde_json::to_vec(const_val).map_err(|e| e.to_string())?;
            return Ok(self.push(SchemaOp::Literal(lit)));
        }

        if let Some(enum_arr) = obj.get("enum").and_then(Value::as_array) {
            if enum_arr.is_empty() {
                return Err("JSON Schema `enum` must not be empty".to_string());
            }
            let mut choices = Vec::with_capacity(enum_arr.len());
            for item in enum_arr {
                let lit = serde_json::to_vec(item).map_err(|e| e.to_string())?;
                choices.push(self.push(SchemaOp::Literal(lit)));
            }
            if choices.len() == 1 {
                return Ok(choices[0]);
            }
            return Ok(self.push(SchemaOp::AnyOf(choices)));
        }

        for comb_key in ["anyOf", "oneOf"] {
            if let Some(arr) = obj.get(comb_key).and_then(Value::as_array) {
                if arr.is_empty() {
                    return Err(format!("JSON Schema `{comb_key}` must not be empty"));
                }
                let mut choices = Vec::with_capacity(arr.len());
                for sub in arr {
                    choices.push(self.compile_node(sub)?);
                }
                if choices.len() == 1 {
                    return Ok(choices[0]);
                }
                return Ok(self.push(SchemaOp::AnyOf(choices)));
            }
        }

        // Handle `"type": ["string", "null"]` unions
        if let Some(type_arr) = obj.get("type").and_then(Value::as_array) {
            let mut choices = Vec::new();
            for t in type_arr {
                if let Some(ts) = t.as_str() {
                    choices.push(self.compile_single_type(ts, obj)?);
                }
            }
            if choices.is_empty() {
                return Ok(self.push(SchemaOp::AnyValue));
            }
            if choices.len() == 1 {
                return Ok(choices[0]);
            }
            return Ok(self.push(SchemaOp::AnyOf(choices)));
        }

        if let Some(ts) = obj.get("type").and_then(Value::as_str) {
            return self.compile_single_type(ts, obj);
        }

        // Infer object or array if `properties` or `items` is present without explicit `type`
        if obj.contains_key("properties") {
            return self.compile_single_type("object", obj);
        }
        if obj.contains_key("items") {
            return self.compile_single_type("array", obj);
        }

        Ok(self.push(SchemaOp::AnyValue))
    }

    fn compile_single_type(
        &mut self,
        ts: &str,
        obj: &'a serde_json::Map<String, Value>,
    ) -> Result<usize, String> {
        match ts {
            "null" => Ok(self.push(SchemaOp::Null)),
            "boolean" => Ok(self.push(SchemaOp::Boolean)),
            "integer" => Ok(self.push(SchemaOp::Integer)),
            "number" => Ok(self.push(SchemaOp::Number)),
            "string" => {
                let min_len = obj
                    .get("minLength")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    .min(65535) as u32;
                let max_len = obj
                    .get("maxLength")
                    .and_then(Value::as_u64)
                    .map(|v| v.min(65535) as u32)
                    .unwrap_or(u32::MAX);
                Ok(self.push(SchemaOp::String { min_len, max_len }))
            }
            "array" => {
                let item_node = if let Some(it) = obj.get("items") {
                    self.compile_node(it)?
                } else {
                    self.push(SchemaOp::AnyValue)
                };
                let min_items = obj
                    .get("minItems")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    .min(1024) as u32;
                let max_items = obj
                    .get("maxItems")
                    .and_then(Value::as_u64)
                    .map(|v| v.min(1024) as u32)
                    .unwrap_or(DEFAULT_MAX_ARRAY_ITEMS.max(min_items));
                Ok(self.push(SchemaOp::Array {
                    item_node,
                    min_items,
                    max_items,
                }))
            }
            "object" => {
                let props_map = obj.get("properties").and_then(Value::as_object);
                let addl = obj.get("additionalProperties");
                let allow_additional = match addl {
                    Some(Value::Bool(b)) => *b,
                    Some(Value::Object(_)) => true,
                    _ => props_map.is_none_or(|m| m.is_empty()),
                };
                let Some(pm) = props_map else {
                    return Ok(self.push(SchemaOp::AnyObject));
                };
                if pm.is_empty() && allow_additional {
                    return Ok(self.push(SchemaOp::AnyObject));
                }
                let req_set: HashSet<&str> = obj
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let mut props = Vec::with_capacity(pm.len().min(63));
                let mut req_mask = 0u64;
                let mut overflow_props = false;
                for (k, sub_v) in pm {
                    if props.len() >= 63 {
                        overflow_props = true;
                        break;
                    }
                    let idx = props.len();
                    let mut key_lit = serde_json::to_vec(k).map_err(|e| e.to_string())?;
                    key_lit.push(b':');
                    let val_node = self.compile_node(sub_v)?;
                    if req_set.contains(k.as_str()) {
                        req_mask |= 1u64 << idx;
                    }
                    props.push(ObjectProp {
                        key_literal: key_lit,
                        value_node: val_node,
                    });
                }
                Ok(self.push(SchemaOp::StrictObject {
                    props,
                    req_mask,
                    allow_additional: allow_additional || overflow_props,
                }))
            }
            other => Err(format!("Unsupported JSON Schema type `{other}`")),
        }
    }
}

impl CompiledJsonSchema {
    /// Compiles arbitrary `{"type": "json_object"}` RFC 8259 JSON object constraint.
    pub fn any_json_object() -> Self {
        Self {
            ops: vec![SchemaOp::AnyObject],
            root: 0,
            memo: RwLock::new(HashMap::new()),
        }
    }

    /// Compiles OpenAI `response_format.json_schema` (accepts either `{"name": ..., "schema": {...}}`
    /// or a direct JSON Schema object `{...}`).
    pub fn from_response_format_schema(raw: &Value) -> Result<Self, String> {
        let schema_doc = if let Some(inner) = raw.get("schema").filter(|v| v.is_object()) {
            inner
        } else {
            raw
        };
        let mut compiler = SchemaCompiler::new(schema_doc);
        let root = compiler.compile_node(schema_doc)?;
        Ok(Self {
            ops: compiler.ops,
            root,
            memo: RwLock::new(HashMap::new()),
        })
    }

    fn initial_state(&self) -> MultiBranchState {
        let mut out = Vec::new();
        self.expand_schema_start(self.root, Vec::new(), &mut out);
        dedup_branches(&mut out);
        MultiBranchState { branches: out }
    }

    fn expand_schema_start(&self, node: usize, stack: Vec<Frame>, out: &mut Vec<BranchState>) {
        if out.len() >= MAX_BRANCHES {
            return;
        }
        match &self.ops[node] {
            SchemaOp::AnyOf(choices) => {
                for &c in choices {
                    self.expand_schema_start(c, stack.clone(), out);
                }
            }
            SchemaOp::AnyValue => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectAnyValue,
                });
            }
            SchemaOp::AnyObject => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectByte {
                        want: b'{',
                        then: NextAfterByte::AnyObjStart,
                    },
                });
            }
            SchemaOp::Null => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::Literal {
                        bytes: b"null".to_vec(),
                        pos: 0,
                    },
                });
            }
            SchemaOp::Boolean => {
                out.push(BranchState {
                    stack: stack.clone(),
                    active: ActiveAtom::Literal {
                        bytes: b"true".to_vec(),
                        pos: 0,
                    },
                });
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::Literal {
                        bytes: b"false".to_vec(),
                        pos: 0,
                    },
                });
            }
            SchemaOp::Integer => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::Number {
                        allow_float: false,
                        phase: NumPhase::Start,
                    },
                });
            }
            SchemaOp::Number => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::Number {
                        allow_float: true,
                        phase: NumPhase::Start,
                    },
                });
            }
            SchemaOp::String { min_len, max_len } => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::StringStart {
                        min_len: *min_len,
                        max_len: *max_len,
                    },
                });
            }
            SchemaOp::Literal(bytes) => {
                if bytes.is_empty() {
                    self.finish_value(stack, out);
                } else {
                    out.push(BranchState {
                        stack,
                        active: ActiveAtom::Literal {
                            bytes: bytes.clone(),
                            pos: 0,
                        },
                    });
                }
            }
            SchemaOp::Array {
                item_node,
                min_items,
                max_items,
            } => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectByte {
                        want: b'[',
                        then: NextAfterByte::ArrayStart {
                            item_node: *item_node,
                            count: 0,
                            min_items: *min_items,
                            max_items: *max_items,
                        },
                    },
                });
            }
            SchemaOp::StrictObject { .. } => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectByte {
                        want: b'{',
                        then: NextAfterByte::StrictObjStart { schema_node: node },
                    },
                });
            }
        }
    }

    fn enter_strict_obj_from(
        &self,
        schema_node: usize,
        seen_mask: u64,
        stack: Vec<Frame>,
        out: &mut Vec<BranchState>,
    ) {
        if out.len() >= MAX_BRANCHES {
            return;
        }
        let SchemaOp::StrictObject {
            props,
            req_mask,
            allow_additional,
        } = &self.ops[schema_node]
        else {
            return;
        };

        let emitted_any = seen_mask != 0;
        let all_req_met = (seen_mask & *req_mask) == *req_mask;

        // 1. Allow closing `}` once all required properties have been emitted.
        if all_req_met {
            out.push(BranchState {
                stack: stack.clone(),
                active: ActiveAtom::ExpectByte {
                    want: b'}',
                    then: NextAfterByte::ValueDone,
                },
            });
        }

        // 2. Allow emitting any unseen declared property in arbitrary key order.
        for (i, prop) in props.iter().enumerate() {
            if out.len() >= MAX_BRANCHES {
                break;
            }
            let bit = 1u64 << i;
            if (seen_mask & bit) != 0 {
                continue;
            }
            let mut st_emit = stack.clone();
            st_emit.push(Frame::StrictObjAfterProp {
                schema_node,
                seen_mask: seen_mask | bit,
            });
            st_emit.push(Frame::ThenSchemaValue {
                value_node: prop.value_node,
            });
            let mut prefix = Vec::with_capacity(prop.key_literal.len() + 1);
            if emitted_any {
                prefix.push(b',');
            }
            prefix.extend_from_slice(&prop.key_literal);
            out.push(BranchState {
                stack: st_emit,
                active: ActiveAtom::Literal {
                    bytes: prefix,
                    pos: 0,
                },
            });
        }

        // 3. When `additionalProperties` is allowed, permit arbitrary extra `"key": value` pairs.
        if *allow_additional && out.len() < MAX_BRANCHES {
            let mut st_extra = stack;
            st_extra.push(Frame::ThenStrictExtraColon {
                schema_node,
                seen_mask: seen_mask | (1u64 << 63),
            });
            if emitted_any {
                out.push(BranchState {
                    stack: st_extra,
                    active: ActiveAtom::ExpectByte {
                        want: b',',
                        then: NextAfterByte::AnyObjKeyNoPush,
                    },
                });
            } else {
                out.push(BranchState {
                    stack: st_extra,
                    active: ActiveAtom::StringStart {
                        min_len: 0,
                        max_len: u32::MAX,
                    },
                });
            }
        }
    }

    fn finish_value(&self, mut stack: Vec<Frame>, out: &mut Vec<BranchState>) {
        if out.len() >= MAX_BRANCHES {
            return;
        }
        let Some(top) = stack.pop() else {
            out.push(BranchState {
                stack,
                active: ActiveAtom::Done,
            });
            return;
        };
        match top {
            Frame::ThenSchemaValue { value_node } => {
                self.expand_schema_start(value_node, stack, out);
            }
            Frame::ThenAnyObjColon => {
                stack.push(Frame::AnyObjAfterValue);
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectByte {
                        want: b':',
                        then: NextAfterByte::AnyValue,
                    },
                });
            }
            Frame::ThenStrictExtraColon {
                schema_node,
                seen_mask,
            } => {
                stack.push(Frame::StrictObjAfterProp {
                    schema_node,
                    seen_mask,
                });
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectByte {
                        want: b':',
                        then: NextAfterByte::AnyValue,
                    },
                });
            }
            Frame::AnyObjAfterValue => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::AnyObjCommaOrClose,
                });
            }
            Frame::AnyArrAfterValue { count, max_items } => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ArrCommaOrClose {
                        item_node: usize::MAX,
                        count,
                        min_items: 0,
                        max_items,
                    },
                });
            }
            Frame::StrictArrAfterValue {
                item_node,
                count,
                min_items,
                max_items,
            } => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ArrCommaOrClose {
                        item_node,
                        count,
                        min_items,
                        max_items,
                    },
                });
            }
            Frame::StrictObjAfterProp {
                schema_node,
                seen_mask,
            } => {
                self.enter_strict_obj_from(schema_node, seen_mask, stack, out);
            }
        }
    }

    fn step_branch(&self, br: &BranchState, b: u8, out: &mut Vec<BranchState>) {
        if out.len() >= MAX_BRANCHES {
            return;
        }
        match &br.active {
            ActiveAtom::Done => {
                // No trailing bytes allowed after root JSON closes (forces immediate EOS/<|eot|>).
            }
            ActiveAtom::Literal { bytes, pos } => {
                if bytes[*pos] == b {
                    if *pos + 1 == bytes.len() {
                        if matches!(bytes.last(), Some(b':')) {
                            out.push(BranchState {
                                stack: br.stack.clone(),
                                active: ActiveAtom::OptionalSpaceBeforeFinish,
                            });
                        }
                        self.finish_value(br.stack.clone(), out);
                    } else {
                        if bytes[*pos] == b',' {
                            // Also allow `, "` with a single space after `,`
                            out.push(BranchState {
                                stack: br.stack.clone(),
                                active: ActiveAtom::OptionalSpaceInLiteral {
                                    bytes: bytes.clone(),
                                    pos: *pos + 1,
                                },
                            });
                        }
                        out.push(BranchState {
                            stack: br.stack.clone(),
                            active: ActiveAtom::Literal {
                                bytes: bytes.clone(),
                                pos: *pos + 1,
                            },
                        });
                    }
                }
            }
            ActiveAtom::OptionalSpaceInLiteral { bytes, pos } => {
                if b == b' ' {
                    out.push(BranchState {
                        stack: br.stack.clone(),
                        active: ActiveAtom::Literal {
                            bytes: bytes.clone(),
                            pos: *pos,
                        },
                    });
                }
            }
            ActiveAtom::OptionalSpaceBeforeFinish => {
                if b == b' ' {
                    self.finish_value(br.stack.clone(), out);
                }
            }
            ActiveAtom::ExpectByte { want, then } => {
                if b == *want {
                    self.apply_after_byte(then, br.stack.clone(), out);
                }
            }
            ActiveAtom::AnyObjOpenOrClose => {
                if b == b'}' {
                    self.finish_value(br.stack.clone(), out);
                } else if b == b'"' {
                    let mut st = br.stack.clone();
                    st.push(Frame::ThenAnyObjColon);
                    out.push(BranchState {
                        stack: st,
                        active: ActiveAtom::InString {
                            len: 0,
                            min_len: 0,
                            max_len: u32::MAX,
                            sub: StrSub::Normal,
                        },
                    });
                }
            }
            ActiveAtom::AnyObjCommaOrClose => {
                if b == b'}' {
                    self.finish_value(br.stack.clone(), out);
                } else if b == b',' {
                    let mut st = br.stack.clone();
                    st.push(Frame::ThenAnyObjColon);
                    out.push(BranchState {
                        stack: st.clone(),
                        active: ActiveAtom::StringStart {
                            min_len: 0,
                            max_len: u32::MAX,
                        },
                    });
                    out.push(BranchState {
                        stack: st,
                        active: ActiveAtom::ExpectByte {
                            want: b' ',
                            then: NextAfterByte::StringKeyStart,
                        },
                    });
                }
            }
            ActiveAtom::ArrCommaOrClose {
                item_node,
                count,
                min_items,
                max_items,
            } => {
                if b == b']' && *count >= *min_items {
                    self.finish_value(br.stack.clone(), out);
                } else if b == b',' && *count < *max_items {
                    let mut st = br.stack.clone();
                    if *item_node == usize::MAX {
                        st.push(Frame::AnyArrAfterValue {
                            count: *count + 1,
                            max_items: *max_items,
                        });
                        out.push(BranchState {
                            stack: st,
                            active: ActiveAtom::ExpectAnyValue,
                        });
                    } else {
                        st.push(Frame::StrictArrAfterValue {
                            item_node: *item_node,
                            count: *count + 1,
                            min_items: *min_items,
                            max_items: *max_items,
                        });
                        out.push(BranchState {
                            stack: st.clone(),
                            active: ActiveAtom::OptionalSpaceBeforeSchema {
                                value_node: *item_node,
                            },
                        });
                        self.expand_schema_start(*item_node, st, out);
                    }
                }
            }
            ActiveAtom::OptionalSpaceBeforeSchema { value_node } => {
                if b == b' ' {
                    self.expand_schema_start(*value_node, br.stack.clone(), out);
                }
            }
            ActiveAtom::ExpectAnyValue => {
                self.step_any_value_first_byte(b, br.stack.clone(), true, out);
            }
            ActiveAtom::ExpectAnyValueNoSpace => {
                self.step_any_value_first_byte(b, br.stack.clone(), false, out);
            }
            ActiveAtom::StringStart { min_len, max_len } => {
                if b == b'"' {
                    out.push(BranchState {
                        stack: br.stack.clone(),
                        active: ActiveAtom::InString {
                            len: 0,
                            min_len: *min_len,
                            max_len: *max_len,
                            sub: StrSub::Normal,
                        },
                    });
                }
            }
            ActiveAtom::InString {
                len,
                min_len,
                max_len,
                sub,
            } => {
                self.step_in_string(b, *len, *min_len, *max_len, *sub, &br.stack, out);
            }
            ActiveAtom::Number { allow_float, phase } => {
                self.step_number(b, *allow_float, *phase, &br.stack, out);
            }
        }
    }

    fn apply_after_byte(&self, then: &NextAfterByte, stack: Vec<Frame>, out: &mut Vec<BranchState>) {
        match then {
            NextAfterByte::ValueDone => self.finish_value(stack, out),
            NextAfterByte::AnyObjStart => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::AnyObjOpenOrClose,
                });
            }
            NextAfterByte::AnyObjKeyNoPush => {
                out.push(BranchState {
                    stack: stack.clone(),
                    active: ActiveAtom::StringStart {
                        min_len: 0,
                        max_len: u32::MAX,
                    },
                });
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectByte {
                        want: b' ',
                        then: NextAfterByte::StringKeyStart,
                    },
                });
            }
            NextAfterByte::StringKeyStart => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::StringStart {
                        min_len: 0,
                        max_len: u32::MAX,
                    },
                });
            }
            NextAfterByte::AnyValue => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectAnyValue,
                });
            }
            NextAfterByte::ArrayStart {
                item_node,
                count,
                min_items,
                max_items,
            } => {
                if *min_items == 0 {
                    out.push(BranchState {
                        stack: stack.clone(),
                        active: ActiveAtom::ExpectByte {
                            want: b']',
                            then: NextAfterByte::ValueDone,
                        },
                    });
                }
                if *count < *max_items {
                    let mut st = stack;
                    st.push(Frame::StrictArrAfterValue {
                        item_node: *item_node,
                        count: 1,
                        min_items: *min_items,
                        max_items: *max_items,
                    });
                    self.expand_schema_start(*item_node, st, out);
                }
            }
            NextAfterByte::StrictObjStart { schema_node } => {
                self.enter_strict_obj_from(*schema_node, 0, stack, out);
            }
        }
    }

    fn step_any_value_first_byte(
        &self,
        b: u8,
        mut stack: Vec<Frame>,
        allow_space: bool,
        out: &mut Vec<BranchState>,
    ) {
        match b {
            b' ' if allow_space => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectAnyValueNoSpace,
                });
            }
            b'{' => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::AnyObjOpenOrClose,
                });
            }
            b'[' => {
                out.push(BranchState {
                    stack: stack.clone(),
                    active: ActiveAtom::ExpectByte {
                        want: b']',
                        then: NextAfterByte::ValueDone,
                    },
                });
                stack.push(Frame::AnyArrAfterValue {
                    count: 1,
                    max_items: DEFAULT_MAX_ARRAY_ITEMS,
                });
                // Note: next byte starts item 0 without consuming any byte yet!
                // Wait: we ALREADY consumed `[`, so item 0 expects its first byte on the NEXT step:
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::ExpectAnyValue,
                });
            }
            b'"' => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::InString {
                        len: 0,
                        min_len: 0,
                        max_len: u32::MAX,
                        sub: StrSub::Normal,
                    },
                });
            }
            b't' => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::Literal {
                        bytes: b"true".to_vec(),
                        pos: 1,
                    },
                });
            }
            b'f' => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::Literal {
                        bytes: b"false".to_vec(),
                        pos: 1,
                    },
                });
            }
            b'n' => {
                out.push(BranchState {
                    stack,
                    active: ActiveAtom::Literal {
                        bytes: b"null".to_vec(),
                        pos: 1,
                    },
                });
            }
            b'-' | b'0'..=b'9' => {
                let tmp = BranchState {
                    stack,
                    active: ActiveAtom::Number {
                        allow_float: true,
                        phase: NumPhase::Start,
                    },
                };
                self.step_branch(&tmp, b, out);
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_in_string(
        &self,
        b: u8,
        len: u32,
        min_len: u32,
        max_len: u32,
        sub: StrSub,
        stack: &[Frame],
        out: &mut Vec<BranchState>,
    ) {
        match sub {
            StrSub::Normal => {
                if b == b'"' {
                    if len >= min_len {
                        self.finish_value(stack.to_vec(), out);
                    }
                    return;
                }
                if len >= max_len {
                    return;
                }
                if b == b'\\' {
                    out.push(BranchState {
                        stack: stack.to_vec(),
                        active: ActiveAtom::InString {
                            len,
                            min_len,
                            max_len,
                            sub: StrSub::Escape,
                        },
                    });
                } else if (0x20..=0x7F).contains(&b) {
                    // Printable single-byte ASCII (0x7F DEL disallowed in clean JSON strings; allow 0x20..=0x7E)
                    if b <= 0x7E {
                        out.push(BranchState {
                            stack: stack.to_vec(),
                            active: ActiveAtom::InString {
                                len: len.saturating_add(1),
                                min_len,
                                max_len,
                                sub: StrSub::Normal,
                            },
                        });
                    }
                } else if (0xC2..=0xDF).contains(&b) {
                    out.push(BranchState {
                        stack: stack.to_vec(),
                        active: ActiveAtom::InString {
                            len,
                            min_len,
                            max_len,
                            sub: StrSub::Utf8Cont {
                                rem: 1,
                                lo: 0x80,
                                hi: 0xBF,
                            },
                        },
                    });
                } else if (0xE0..=0xEF).contains(&b) {
                    let (lo, hi) = match b {
                        0xE0 => (0xA0, 0xBF),
                        0xED => (0x80, 0x9F),
                        _ => (0x80, 0xBF),
                    };
                    out.push(BranchState {
                        stack: stack.to_vec(),
                        active: ActiveAtom::InString {
                            len,
                            min_len,
                            max_len,
                            sub: StrSub::Utf8Cont { rem: 2, lo, hi },
                        },
                    });
                } else if (0xF0..=0xF4).contains(&b) {
                    let (lo, hi) = match b {
                        0xF0 => (0x90, 0xBF),
                        0xF4 => (0x80, 0x8F),
                        _ => (0x80, 0xBF),
                    };
                    out.push(BranchState {
                        stack: stack.to_vec(),
                        active: ActiveAtom::InString {
                            len,
                            min_len,
                            max_len,
                            sub: StrSub::Utf8Cont { rem: 3, lo, hi },
                        },
                    });
                }
            }
            StrSub::Escape => {
                if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    out.push(BranchState {
                        stack: stack.to_vec(),
                        active: ActiveAtom::InString {
                            len: len.saturating_add(1),
                            min_len,
                            max_len,
                            sub: StrSub::Normal,
                        },
                    });
                } else if b == b'u' {
                    out.push(BranchState {
                        stack: stack.to_vec(),
                        active: ActiveAtom::InString {
                            len,
                            min_len,
                            max_len,
                            sub: StrSub::Hex(4),
                        },
                    });
                }
            }
            StrSub::Hex(rem) => {
                if b.is_ascii_hexdigit() {
                    let next_sub = if rem <= 1 {
                        StrSub::Normal
                    } else {
                        StrSub::Hex(rem - 1)
                    };
                    let next_len = if rem <= 1 { len.saturating_add(1) } else { len };
                    out.push(BranchState {
                        stack: stack.to_vec(),
                        active: ActiveAtom::InString {
                            len: next_len,
                            min_len,
                            max_len,
                            sub: next_sub,
                        },
                    });
                }
            }
            StrSub::Utf8Cont { rem, lo, hi } => {
                if (lo..=hi).contains(&b) {
                    let next_sub = if rem <= 1 {
                        StrSub::Normal
                    } else {
                        StrSub::Utf8Cont {
                            rem: rem - 1,
                            lo: 0x80,
                            hi: 0xBF,
                        }
                    };
                    let next_len = if rem <= 1 { len.saturating_add(1) } else { len };
                    out.push(BranchState {
                        stack: stack.to_vec(),
                        active: ActiveAtom::InString {
                            len: next_len,
                            min_len,
                            max_len,
                            sub: next_sub,
                        },
                    });
                }
            }
        }
    }

    fn step_number(
        &self,
        b: u8,
        allow_float: bool,
        phase: NumPhase,
        stack: &[Frame],
        out: &mut Vec<BranchState>,
    ) {
        let next_phase = match phase {
            NumPhase::Start => match b {
                b'-' => Some(NumPhase::AfterMinus),
                b'0' => Some(NumPhase::LeadingZero),
                b'1'..=b'9' => Some(NumPhase::IntDigits),
                _ => None,
            },
            NumPhase::AfterMinus => match b {
                b'0' => Some(NumPhase::LeadingZero),
                b'1'..=b'9' => Some(NumPhase::IntDigits),
                _ => None,
            },
            NumPhase::LeadingZero => match b {
                b'.' if allow_float => Some(NumPhase::AfterDot),
                b'e' | b'E' if allow_float => Some(NumPhase::AfterExp),
                _ => None,
            },
            NumPhase::IntDigits => match b {
                b'0'..=b'9' => Some(NumPhase::IntDigits),
                b'.' if allow_float => Some(NumPhase::AfterDot),
                b'e' | b'E' if allow_float => Some(NumPhase::AfterExp),
                _ => None,
            },
            NumPhase::AfterDot => match b {
                b'0'..=b'9' => Some(NumPhase::FracDigits),
                _ => None,
            },
            NumPhase::FracDigits => match b {
                b'0'..=b'9' => Some(NumPhase::FracDigits),
                b'e' | b'E' => Some(NumPhase::AfterExp),
                _ => None,
            },
            NumPhase::AfterExp => match b {
                b'+' | b'-' => Some(NumPhase::AfterExpSign),
                b'0'..=b'9' => Some(NumPhase::ExpDigits),
                _ => None,
            },
            NumPhase::AfterExpSign | NumPhase::ExpDigits => match b {
                b'0'..=b'9' => Some(NumPhase::ExpDigits),
                _ => None,
            },
        };

        if let Some(np) = next_phase {
            out.push(BranchState {
                stack: stack.to_vec(),
                active: ActiveAtom::Number {
                    allow_float,
                    phase: np,
                },
            });
        }

        // Numbers have no explicit closing delimiter: if `phase` is already a valid complete
        // number (`LeadingZero`, `IntDigits`, `FracDigits`, `ExpDigits`), then `b` may instead be
        // the first byte of whatever follows the finished number value on `stack`!
        if matches!(
            phase,
            NumPhase::LeadingZero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
        ) {
            let mut finished = Vec::new();
            self.finish_value(stack.to_vec(), &mut finished);
            for fbr in &finished {
                self.step_branch(fbr, b, out);
            }
        }
    }

    fn step_state(&self, st: &MultiBranchState, b: u8) -> MultiBranchState {
        let mut next = Vec::new();
        for br in &st.branches {
            self.step_branch(br, b, &mut next);
            if next.len() >= MAX_BRANCHES {
                break;
            }
        }
        dedup_branches(&mut next);
        MultiBranchState { branches: next }
    }

    pub fn compute_mask(&self, trie: &VocabByteTrie, st: &MultiBranchState) -> Arc<Vec<u32>> {
        if st.is_only_done() {
            return Arc::clone(&trie.eos_only_mask);
        }

        // Normalize `len` in unbounded `InString` states (`max_len == u32::MAX && len >= min_len`)
        // so every character inside a free-text JSON string shares ONE single memoized bitmask!
        let sig = st.memo_signature();
        if let Ok(guard) = self.memo.read() {
            if let Some(hit) = guard.get(&sig) {
                return Arc::clone(hit);
            }
        }

        // Ultra-fast shared optimization when state is a single unbounded `InString` branch
        // whose closing `"` is followed by a complex stack, vs purely interior tokens without `"`:
        // Trie DFS already visits only reachable nodes; with memoization by `sig`, each distinct
        // `(stack, atom)` is computed at most ONCE across the entire server lifetime!
        let mut mask = vec![0u32; trie.mask_words];
        if st.has_done() {
            for (dst, &src) in mask.iter_mut().zip(trie.eos_only_mask.iter()) {
                *dst |= src;
            }
        }

        let has_unbounded_normal_str = st.branches.iter().any(|b| {
            matches!(
                b.active,
                ActiveAtom::InString {
                    max_len: u32::MAX,
                    sub: StrSub::Normal,
                    ..
                }
            )
        });
        let prune_pure_str_subtrees = has_unbounded_normal_str
            && st.branches.iter().all(|b| {
                matches!(
                    b.active,
                    ActiveAtom::Done
                        | ActiveAtom::InString {
                            max_len: u32::MAX,
                            sub: StrSub::Normal,
                            ..
                        }
                )
            });
        if has_unbounded_normal_str {
            for (dst, &src) in mask.iter_mut().zip(trie.pure_str_1plus_mask.iter()) {
                *dst |= src;
            }
        }

        self.dfs_trie(trie, 0, st, &mut mask, prune_pure_str_subtrees);

        // Safety fallback: if no bit was set (e.g. unsatisfiable user schema), permit EOS so decode terminates cleanly.
        if mask.iter().all(|&w| w == 0) {
            return Arc::clone(&trie.eos_only_mask);
        }

        let arc = Arc::new(mask);
        if let Ok(mut guard) = self.memo.write() {
            if guard.len() < MAX_MEMO_STATES {
                guard.insert(sig, Arc::clone(&arc));
            }
        }
        arc
    }

    fn dfs_trie(
        &self,
        trie: &VocabByteTrie,
        node_idx: usize,
        st: &MultiBranchState,
        mask: &mut [u32],
        prune_pure_str: bool,
    ) {
        let node = &trie.nodes[node_idx];
        if node_idx != 0 {
            for &tid in &node.terminal_tokens {
                mask[(tid as usize) >> 5] |= 1u32 << (tid & 31);
            }
        }
        if st.is_only_done() {
            return;
        }
        for &(b, child_u32) in &node.edges {
            let child_idx = child_u32 as usize;
            if prune_pure_str && !trie.nodes[child_idx].has_non_pure_str {
                continue;
            }
            let next_st = self.step_state(st, b);
            if !next_st.branches.is_empty() {
                let child_prune = prune_pure_str
                    && next_st.branches.iter().any(|br| {
                        matches!(
                            br.active,
                            ActiveAtom::InString {
                                max_len: u32::MAX,
                                sub: StrSub::Normal,
                                ..
                            }
                        )
                    })
                    && next_st.branches.iter().all(|br| {
                        matches!(
                            br.active,
                            ActiveAtom::Done
                                | ActiveAtom::InString {
                                    max_len: u32::MAX,
                                    sub: StrSub::Normal,
                                    ..
                                }
                        )
                    });
                self.dfs_trie(trie, child_idx, &next_st, mask, child_prune);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum StrSub {
    Normal,
    Escape,
    Hex(u8),
    Utf8Cont { rem: u8, lo: u8, hi: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NumPhase {
    Start,
    AfterMinus,
    LeadingZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum NextAfterByte {
    ValueDone,
    AnyObjStart,
    AnyObjKeyNoPush,
    StringKeyStart,
    AnyValue,
    ArrayStart {
        item_node: usize,
        count: u32,
        min_items: u32,
        max_items: u32,
    },
    StrictObjStart {
        schema_node: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Frame {
    ThenSchemaValue {
        value_node: usize,
    },
    ThenAnyObjColon,
    ThenStrictExtraColon {
        schema_node: usize,
        seen_mask: u64,
    },
    AnyObjAfterValue,
    AnyArrAfterValue {
        count: u32,
        max_items: u32,
    },
    StrictArrAfterValue {
        item_node: usize,
        count: u32,
        min_items: u32,
        max_items: u32,
    },
    StrictObjAfterProp {
        schema_node: usize,
        seen_mask: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ActiveAtom {
    Done,
    Literal {
        bytes: Vec<u8>,
        pos: usize,
    },
    OptionalSpaceInLiteral {
        bytes: Vec<u8>,
        pos: usize,
    },
    OptionalSpaceBeforeFinish,
    OptionalSpaceBeforeSchema {
        value_node: usize,
    },
    ExpectByte {
        want: u8,
        then: NextAfterByte,
    },
    AnyObjOpenOrClose,
    AnyObjCommaOrClose,
    ArrCommaOrClose {
        item_node: usize,
        count: u32,
        min_items: u32,
        max_items: u32,
    },
    ExpectAnyValue,
    ExpectAnyValueNoSpace,
    StringStart {
        min_len: u32,
        max_len: u32,
    },
    InString {
        len: u32,
        min_len: u32,
        max_len: u32,
        sub: StrSub,
    },
    Number {
        allow_float: bool,
        phase: NumPhase,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BranchState {
    stack: Vec<Frame>,
    active: ActiveAtom,
}

impl BranchState {
    fn normalized_for_memo(&self) -> Self {
        let mut c = self.clone();
        if let ActiveAtom::InString {
            ref mut len,
            min_len,
            max_len,
            ..
        } = c.active
        {
            if max_len == u32::MAX && *len >= min_len {
                *len = min_len;
            }
        }
        c
    }
}

fn dedup_branches(v: &mut Vec<BranchState>) {
    if v.len() <= 1 {
        return;
    }
    let mut seen = HashSet::with_capacity(v.len());
    v.retain(|b| seen.insert(b.normalized_for_memo()));
}

#[derive(Clone, Debug)]
pub struct MultiBranchState {
    branches: Vec<BranchState>,
}

impl MultiBranchState {
    #[inline]
    pub fn has_done(&self) -> bool {
        self.branches
            .iter()
            .any(|b| matches!(b.active, ActiveAtom::Done))
    }

    #[inline]
    pub fn is_only_done(&self) -> bool {
        !self.branches.is_empty()
            && self
                .branches
                .iter()
                .all(|b| matches!(b.active, ActiveAtom::Done))
    }

    fn memo_signature(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for b in &self.branches {
            b.normalized_for_memo().hash(&mut hasher);
        }
        hasher.finish()
    }
}

#[derive(Clone, Debug)]
enum ReasoningGate {
    Active,
    /// Muse Glimmer `<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>`:
    /// parses recipient headers until a non-`self` (`user` / `commentary`) `<|message|>` opens.
    WaitGlimmer {
        msg_id: u32,
        eom_id: u32,
        start_id: Option<u32>,
        in_header: bool,
        header_bytes: Vec<u8>,
    },
    /// Generic `<think>...</think>` or `<|channel>thought...<channel|>` end tag token.
    WaitCloseToken {
        close_id: u32,
    },
}

/// Per-request live JSON / JSON-Schema constraint controller.
#[derive(Clone)]
pub struct JsonGrammarSession {
    schema: Arc<CompiledJsonSchema>,
    trie: Arc<VocabByteTrie>,
    gate: ReasoningGate,
    state: MultiBranchState,
}

impl JsonGrammarSession {
    pub fn new(
        schema: Arc<CompiledJsonSchema>,
        trie: Arc<VocabByteTrie>,
        tokenizer: &Tokenizer,
        reasoning_active: bool,
    ) -> Self {
        let gate = if !reasoning_active {
            ReasoningGate::Active
        } else if let (Some(eom_id), Some(msg_id)) = (
            tokenizer.token_to_id("<|eom|>"),
            tokenizer.token_to_id("<|message|>"),
        ) {
            ReasoningGate::WaitGlimmer {
                msg_id,
                eom_id,
                start_id: tokenizer.token_to_id("<|start|>"),
                in_header: true,
                header_bytes: Vec::new(),
            }
        } else if let Some(close_id) = tokenizer
            .token_to_id("</think>")
            .or_else(|| tokenizer.token_to_id("<channel|>"))
        {
            ReasoningGate::WaitCloseToken { close_id }
        } else {
            ReasoningGate::Active
        };
        let state = schema.initial_state();
        Self {
            schema,
            trie,
            gate,
            state,
        }
    }

    #[inline]
    pub fn is_constraining_now(&self) -> bool {
        matches!(self.gate, ReasoningGate::Active)
    }

    /// Returns `Some(mask)` (`[u32; mask_words]`) when currently inside the JSON output channel,
    /// or `None` while still inside an unconstrained reasoning block.
    pub fn current_mask(&self) -> Option<Arc<Vec<u32>>> {
        if !self.is_constraining_now() {
            return None;
        }
        Some(self.schema.compute_mask(&self.trie, &self.state))
    }

    /// Advances the session by one committed token ID. Returns `false` if the token was invalid.
    pub fn advance_token(&mut self, tok_id: u32) -> bool {
        match &mut self.gate {
            ReasoningGate::WaitGlimmer {
                msg_id,
                eom_id,
                start_id,
                in_header,
                header_bytes,
            } => {
                if *in_header {
                    if tok_id == *msg_id {
                        let is_self = {
                            let hdr = String::from_utf8_lossy(header_bytes);
                            let recipient = hdr
                                .split_whitespace()
                                .find_map(|w| w.strip_prefix("to="))
                                .unwrap_or("user");
                            recipient == "self"
                        };
                        header_bytes.clear();
                        if is_self {
                            *in_header = false;
                        } else {
                            self.gate = ReasoningGate::Active;
                        }
                    } else if Some(tok_id) == *start_id {
                        header_bytes.clear();
                    } else if header_bytes.len() < 128 {
                        header_bytes.extend_from_slice(self.trie.token_bytes(tok_id));
                    }
                } else if tok_id == *eom_id || Some(tok_id) == *start_id {
                    *in_header = true;
                    header_bytes.clear();
                }
                return true;
            }
            ReasoningGate::WaitCloseToken { close_id } => {
                if tok_id == *close_id {
                    self.gate = ReasoningGate::Active;
                }
                return true;
            }
            ReasoningGate::Active => {}
        }

        if self.trie.is_stop_token(tok_id) {
            return self.state.has_done();
        }
        let raw = self.trie.token_bytes(tok_id);
        if raw.is_empty() {
            return false;
        }
        let mut cur = self.state.clone();
        for &b in raw {
            cur = self.schema.step_state(&cur, b);
            if cur.branches.is_empty() {
                return false;
            }
        }
        self.state = cur;
        true
    }

    /// Walks a speculative draft sequence `[draft_0, draft_1, ..., draft_{k-1}]` from the current
    /// state (after `anchor` has already been committed!) and produces per-position GPU logit
    /// masks `[mask_0, mask_1, ..., mask_m]` (`1 <= m <= k + 1`), truncating the draft sequence
    /// immediately before the first draft token that violates the grammar so parallel 30B target
    /// verification produces 100% exact schema-constrained outputs!
    pub fn prepare_speculative_chain(&self, drafts: &[u32]) -> (usize, Vec<Option<Arc<Vec<u32>>>>) {
        let mut masks = Vec::with_capacity(drafts.len() + 1);
        let mut sim = self.clone();
        masks.push(sim.current_mask());
        let mut valid_drafts = 0usize;
        for &dt in drafts {
            let was_constraining = sim.is_constraining_now();
            if was_constraining && self.trie.is_stop_token(dt) {
                break;
            }
            if !sim.advance_token(dt) {
                break;
            }
            valid_drafts += 1;
            masks.push(sim.current_mask());
            if sim.is_constraining_now() && sim.state.is_only_done() {
                break;
            }
        }
        (valid_drafts, masks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_state_accepts_str(schema: &CompiledJsonSchema, s: &str) -> bool {
        let mut st = schema.initial_state();
        for &b in s.as_bytes() {
            st = schema.step_state(&st, b);
            if st.branches.is_empty() {
                return false;
            }
        }
        st.has_done()
    }

    #[test]
    fn strict_json_schema_enforces_keys_enums_numbers_and_arrays() {
        let raw_schema = json!({
            "name": "moderation_result",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "verdict": { "type": "string", "enum": ["PASS", "BLOCK"] },
                    "score": { "type": "number" },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 2 },
                        "minItems": 1,
                        "maxItems": 3
                    },
                    "note": { "type": ["string", "null"] }
                },
                "required": ["verdict", "score", "tags"],
                "additionalProperties": false
            }
        });
        let compiled = CompiledJsonSchema::from_response_format_schema(&raw_schema).unwrap();

        assert!(test_state_accepts_str(
            &compiled,
            r#"{"verdict":"BLOCK","score":0.98,"tags":["gambling","flash"],"note":null}"#
        ));
        assert!(test_state_accepts_str(
            &compiled,
            r#"{"verdict": "PASS","score": 1,"tags":["clean"]}"#
        ));
        assert!(test_state_accepts_str(
            &compiled,
            r#"{"verdict":"PASS","score":0.12,"tags":["中文标签"],"note":"合规内容"}"#
        ));

        // Reject invalid enum
        assert!(!test_state_accepts_str(
            &compiled,
            r#"{"verdict":"MAYBE","score":0.5,"tags":["ok"]}"#
        ));
        // Reject missing required `tags`
        assert!(!test_state_accepts_str(
            &compiled,
            r#"{"verdict":"PASS","score":0.5}"#
        ));
        // Reject empty `tags` (`minItems: 1`)
        assert!(!test_state_accepts_str(
            &compiled,
            r#"{"verdict":"PASS","score":0.5,"tags":[]}"#
        ));
        // Reject trailing markdown/garbage after root `}`
        assert!(!test_state_accepts_str(
            &compiled,
            r#"{"verdict":"PASS","score":0.5,"tags":["ok"]} extra"#
        ));
        // Reject extra unknown property (`additionalProperties: false`)
        assert!(!test_state_accepts_str(
            &compiled,
            r#"{"verdict":"PASS","score":0.5,"tags":["ok"],"extra":1}"#
        ));
    }

    #[test]
    fn json_object_mode_accepts_arbitrary_nested_rfc8259_objects() {
        let compiled = CompiledJsonSchema::any_json_object();
        assert!(test_state_accepts_str(&compiled, r#"{}"#));
        assert!(test_state_accepts_str(
            &compiled,
            r#"{"rewritten":"高清电影级打光，暖色调","count":3,"ok":true,"meta":{"a":[1,-2.5e3,null]}}"#
        ));
        assert!(!test_state_accepts_str(&compiled, r#"[1,2,3]"#));
        assert!(!test_state_accepts_str(&compiled, r#"```json {"a":1} ```"#));
    }

    #[test]
    fn vocab_byte_trie_bitmasks_and_speculative_chain_enforce_glimmer_channels() {
        use loopy_gguf::{build_mini_glimmer_gguf, GgufFile, MiniGlimmerSpec, MINI_GLIMMER_EOT};

        let bytes = build_mini_glimmer_gguf(&MiniGlimmerSpec::default());
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let stop_ids = vec![MINI_GLIMMER_EOT, tokenizer.eos_token_id()];
        let trie = Arc::new(VocabByteTrie::build(
            &tokenizer,
            tokenizer.vocab_size(),
            &stop_ids,
        ));
        let schema = Arc::new(
            CompiledJsonSchema::from_response_format_schema(&json!({
                "schema": {
                    "type": "object",
                    "properties": {
                        "ok": { "type": "boolean" },
                        "n": { "type": "integer" }
                    },
                    "required": ["ok", "n"],
                    "additionalProperties": false
                }
            }))
            .unwrap(),
        );

        let mut sess = JsonGrammarSession::new(Arc::clone(&schema), Arc::clone(&trie), &tokenizer, true);
        // Before `to=user<|message|>`, session is inside `WaitGlimmer` (`current_mask() == None`).
        assert!(!sess.is_constraining_now());
        assert!(sess.current_mask().is_none());

        // Simulate Glimmer ` to=self<|message|>think<|eom|><|start|>assistant to=user`
        let pre_toks = tokenizer
            .encode(
                " to=self<|message|>think<|eom|><|start|>assistant to=user",
                false,
            )
            .unwrap();
        for &t in &pre_toks {
            assert!(sess.advance_token(t));
            assert!(!sess.is_constraining_now());
        }

        // Now test `prepare_speculative_chain` crossing `<|message|>` with an invalid JSON follow-up `"bad"`:
        let msg_id = tokenizer.token_to_id("<|message|>").unwrap();
        let bad_toks = tokenizer.encode("bad", false).unwrap();
        let mut draft_cross = vec![msg_id];
        draft_cross.extend_from_slice(&bad_toks);
        let (keep, masks) = sess.prepare_speculative_chain(&draft_cross);
        // `<|message|>` is kept (position 0 unconstrained, position 1 constrained!), while `"bad"` is pruned!
        assert_eq!(keep, 1);
        assert_eq!(masks.len(), 2);
        assert!(masks[0].is_none());
        assert!(masks[1].is_some());

        // Commit `<|message|>` and walk a valid JSON payload token-by-token, checking bitmask membership!
        assert!(sess.advance_token(msg_id));
        assert!(sess.is_constraining_now());
        let valid_json_toks = tokenizer.encode(r#"{"ok":true,"n":42}"#, false).unwrap();
        for &t in &valid_json_toks {
            let mask = sess.current_mask().expect("active mask");
            let allowed = (mask[(t as usize) >> 5] & (1u32 << (t & 31))) != 0;
            assert!(allowed, "valid JSON token {t} was masked out!");
            assert!(sess.advance_token(t));
        }
        // Once root `}` closes, only stop tokens (`MINI_GLIMMER_EOT` / `eos`) are unmasked!
        let end_mask = sess.current_mask().expect("end mask");
        assert_ne!(
            end_mask[(MINI_GLIMMER_EOT as usize) >> 5] & (1u32 << (MINI_GLIMMER_EOT & 31)),
            0
        );
        for &bt in &bad_toks {
            assert_eq!(end_mask[(bt as usize) >> 5] & (1u32 << (bt & 31)), 0);
        }
    }
}
