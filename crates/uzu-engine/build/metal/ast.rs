use anyhow::{Context, bail};
use quote::quote;
use serde::Deserialize;

use crate::common::{
    expr_rewrite::rewrite_paths_with,
    identifiers::{ArgumentName, KernelName},
    kernel::{Kernel, KernelArgument, KernelArgumentType, KernelBufferAccess, KernelParameter, KernelParameterType},
};

pub type MetalAstNode = clang_ast::Node<MetalAstKind>;
type IntegerConstants = Box<[(Box<str>, u64)]>;

fn integer_constants_from_source(source: &str) -> IntegerConstants {
    source
        .lines()
        .filter_map(|line| {
            let line = line.trim_start();
            let (name, value) = if let Some(rest) = line.strip_prefix("#define") {
                let (name, value) = rest.trim_start().split_once(char::is_whitespace)?;
                (name, value.split_whitespace().next()?)
            } else {
                // Only accept a complete literal initializer, never a prefix of an expression.
                let (declaration, initializer) = line.strip_prefix("constant ")?.split_once('=')?;
                let declaration = declaration.trim_start();
                let declaration = declaration.strip_prefix("constexpr ").unwrap_or(declaration);
                let name = declaration.trim_start().strip_prefix("uint ")?.trim();
                let (value, _) = initializer.split_once(';')?;
                (name, value.trim())
            };
            let value = value.trim_end_matches(['u', 'U']).parse::<u64>().ok()?;
            Some((name.into(), value))
        })
        .collect()
}

fn expand_integer_constants(
    expression: &str,
    constants: &IntegerConstants,
) -> Box<str> {
    let Ok(mut expr) = syn::parse_str::<syn::Expr>(expression) else {
        return expression.into();
    };
    rewrite_paths_with(&mut expr, |path| {
        let ident = path.get_ident()?;
        let (_, value) = constants.iter().find(|(name, _)| ident == name.as_ref())?;
        syn::parse_str::<syn::Expr>(&value.to_string()).ok()
    });
    quote!(#expr).to_string().into_boxed_str()
}

#[derive(Debug, Clone, Deserialize)]
pub struct MetalAstType {
    #[serde(rename = "qualType")]
    qual_type: Box<str>,
    #[serde(rename = "desugaredQualType")]
    desugared_qual_type: Option<Box<str>>,
}

#[derive(Debug, Clone, Deserialize)]
pub enum MetalAstKind {
    TranslationUnitDecl,
    FunctionTemplateDecl,
    TemplateTypeParmDecl {
        name: Option<Box<str>>,
    },
    NonTypeTemplateParmDecl {
        name: Option<Box<str>>,
        #[serde(rename = "type")]
        ty: MetalAstType,
    },
    FunctionDecl {
        name: Box<str>,
    },
    ParmVarDecl {
        name: Option<Box<str>>,
        range: clang_ast::SourceRange,
        #[serde(rename = "type")]
        ty: MetalAstType,
    },
    AnnotateAttr,
    ConstantExpr,
    ImplicitCastExpr,
    StringLiteral {
        value: Box<str>,
    },
    Other,
}

fn annotation_from_ast_node(annotation_node: MetalAstNode) -> anyhow::Result<Box<[Box<str>]>> {
    if !matches!(annotation_node.kind, MetalAstKind::AnnotateAttr) {
        bail!(
            "unexpected kind of root node: MetalAstKind::AnnotateAttr expected, but {:?} found",
            annotation_node.kind
        );
    }

    annotation_node
        .inner
        .into_iter()
        .map(|mut constant_expr| {
            let MetalAstKind::ConstantExpr = constant_expr.kind else {
                bail!("expected ConstantExpr, found {:?}", constant_expr.kind);
            };

            if constant_expr.inner.len() != 1 {
                bail!("ConstantExpr must have exactly one child, found {}", constant_expr.inner.len());
            }

            let mut implicit_cast_expr = constant_expr.inner.pop().unwrap();

            let MetalAstKind::ImplicitCastExpr = implicit_cast_expr.kind else {
                bail!("expected ImplicitCastExpr, found {:?}", implicit_cast_expr.kind);
            };

            if implicit_cast_expr.inner.len() != 1 {
                bail!("ImplicitCastExpr must have exactly one child, found {}", implicit_cast_expr.inner.len());
            }

            let string_literal = implicit_cast_expr.inner.pop().unwrap();

            let MetalAstKind::StringLiteral {
                value,
            } = string_literal.kind
            else {
                bail!("expected StringLiteral, found {:?}", string_literal.kind);
            };

            // NOTE: string literal includes "" (and is probably not parsed?), using json parse here for now
            serde_json::from_str(&value).context("failed to parse string literal")
        })
        .collect()
}

#[derive(Debug, Clone)]
pub enum MetalGroupsType {
    Direct(Box<str>),
    Indirect,
}

#[derive(Debug, Clone)]
pub enum MetalArgumentType {
    Device,
    Constant,
    Shared(Option<Box<str>>),
    DynamicShared(Box<str>),
    Specialize {
        ty: Box<str>,
        initializer: Option<Box<str>>,
    },
    Axis(Box<str>, Box<str>),
    Groups(MetalGroupsType),
    Threads(Box<str>),
    ThreadContext,
}

#[derive(Debug)]
pub struct MetalArgument {
    pub name: ArgumentName,
    pub c_type: Box<str>,
    pub argument_type: MetalArgumentType,
    pub binding_type: Option<KernelArgumentType>,
    pub condition: Option<Box<str>>,
}

pub fn shared_element_type(c_type: &str) -> &str {
    c_type.split(['*', '&', '(']).next().unwrap_or_default().trim_end()
}

pub fn shared_element_byte_size(c_type: &str) -> anyhow::Result<usize> {
    let element_type = shared_element_type(c_type).rsplit(' ').next().unwrap_or_default();

    // Split the lane digit off vectors: "float4" -> "float", 4.
    let (scalar_name, lanes) = match element_type.chars().last() {
        Some(lane_digit @ '2'..='4') => {
            (element_type.strip_suffix(lane_digit).unwrap(), lane_digit.to_digit(10).unwrap() as usize)
        },
        _ => (element_type, 1),
    };

    let scalar_size = match scalar_name {
        "bool" | "char" | "uchar" => 1,
        "short" | "ushort" | "half" | "bfloat" => 2,
        "int" | "uint" | "float" => 4,
        "long" | "ulong" => 8,
        other => bail!("unsupported threadgroup element type `{other}`"),
    };

    // MSL pads 3-component vectors to 4 lanes, so `float3` is 16 bytes, not 12.
    let padded_lanes = if lanes == 3 {
        4
    } else {
        lanes
    };
    Ok(scalar_size * padded_lanes)
}

impl MetalArgument {
    fn scalar_type_to_rust(c_type: &str) -> anyhow::Result<Box<str>> {
        let mut tokens: Vec<_> = c_type.split_whitespace().collect();
        if tokens.first() == Some(&"const") {
            tokens.remove(0);
        }
        match tokens.as_slice() {
            ["bool"] => Ok("bool".into()),
            ["uint"] | ["uint32_t"] | ["unsigned", "int"] => Ok("u32".into()),
            ["ulong"] | ["uint64_t"] | ["unsigned", "long"] => Ok("u64".into()),
            ["int"] | ["int32_t"] => Ok("i32".into()),
            ["float"] => Ok("f32".into()),
            [vpath] if vpath.starts_with("uzu::") => Ok(vpath.rsplit("::").next().unwrap().into()),
            _ => bail!("unknown scalar type: {c_type}"),
        }
    }

    fn from_ast_node_and_source(
        argument_node: MetalAstNode,
        source: &str,
        integer_constants: &IntegerConstants,
    ) -> anyhow::Result<Self> {
        let MetalAstKind::ParmVarDecl {
            name,
            range,
            ty: MetalAstType {
                qual_type,
                desugared_qual_type,
            },
        } = argument_node.kind
        else {
            bail!("argument isn't ParmVarDecl: {:?}", argument_node.kind);
        };

        let name = name.context("ParmVarDecl has no name")?;

        let c_type = desugared_qual_type.unwrap_or(qual_type);
        // NOTE: Metal 4.1 also names the address space of the argument itself, which is always the thread's.
        let c_type: Box<str> = c_type
            .split_whitespace()
            .map(|token| token.strip_suffix("thread").filter(|rest| rest.ends_with(['*', '&'])).unwrap_or(token))
            .filter(|&token| token != "thread")
            .collect::<Vec<_>>()
            .join(" ")
            .into();

        if argument_node.inner.len() > 1 {
            bail!("more than one annotation on argument ast node");
        }

        let annotation = if let Some(annotation_node) = argument_node.inner.first() {
            Some(annotation_from_ast_node(annotation_node.clone())?)
        } else {
            None
        };

        let start_offset = range.begin.spelling_loc.context("no start location in source range")?.offset;
        let end_offset = range.end.spelling_loc.context("no end location in source range")?.offset;
        let source: Box<str> =
            str::from_utf8(&source.as_bytes()[start_offset..=end_offset]).context("source range is not utf-8")?.into();

        let (argument_type, condition) =
            parse_argument_annotation(&c_type, &source, annotation.as_deref(), integer_constants)?;
        let binding_type = match argument_type {
            MetalArgumentType::Device => Some(KernelArgumentType::Buffer(if c_type.contains("const") {
                KernelBufferAccess::Read
            } else {
                KernelBufferAccess::ReadWrite
            })),
            MetalArgumentType::Constant => {
                let ty = Self::scalar_type_to_rust(c_type.split_whitespace().nth(2).unwrap())?;
                let ty = if c_type.ends_with('*') {
                    if source.contains('[') && source.contains(']') {
                        let lbracket = source.rfind('[').context("sized constant missing size bracket")? + 1;
                        let rbracket = source.rfind(']').context("sized constant missing size bracket")?;
                        format!("&[{ty}; {}]", &source[lbracket..rbracket]).into_boxed_str()
                    } else {
                        format!("&[{ty}]").into_boxed_str()
                    }
                } else {
                    ty
                };
                Some(KernelArgumentType::Value(ty))
            },
            _ => None,
        };

        Ok(Self {
            name: ArgumentName::from(name),
            c_type,
            argument_type,
            binding_type,
            condition,
        })
    }

    fn to_parameter(&self) -> Option<KernelParameter> {
        match &self.argument_type {
            MetalArgumentType::Specialize {
                ty,
                initializer: None,
            } => Some(KernelParameter {
                name: Box::from(&*self.name),
                ty: KernelParameterType::Value(ty.clone()),
            }),
            _ => None,
        }
    }

    pub fn to_common_argument(
        &self,
        indirect_used: &mut bool,
    ) -> Option<KernelArgument> {
        if let Some(ty) = &self.binding_type {
            Some(KernelArgument {
                name: self.name.clone(),
                conditional: self.condition.is_some(),
                ty: ty.clone(),
            })
        } else if matches!(self.argument_type, MetalArgumentType::Groups(MetalGroupsType::Indirect)) && !*indirect_used
        {
            *indirect_used = true;
            Some(KernelArgument {
                name: "__dsl_indirect_dispatch_buffer".into(),
                conditional: false,
                ty: KernelArgumentType::Buffer(KernelBufferAccess::Read),
            })
        } else {
            None
        }
    }
}

fn parse_argument_annotation(
    c_type: &str,
    source: &str,
    annotation: Option<&[Box<str>]>,
    integer_constants: &IntegerConstants,
) -> anyhow::Result<(MetalArgumentType, Option<Box<str>>)> {
    if let Some(annotation) = annotation
        && annotation.first().map(|s| s.as_ref()) == Some("dsl.specialize_if")
    {
        if annotation.len() != 2 {
            bail!("dsl.specialize_if takes 1 argument, found {}", annotation.len() - 1);
        }
        let ty = MetalArgument::scalar_type_to_rust(c_type)?;
        return Ok((
            MetalArgumentType::Specialize {
                ty: format!("Option < {ty} >").into(),
                initializer: None,
            },
            Some(annotation[1].clone()),
        ));
    }

    if let Some(annotation) = annotation
        && annotation.first().map(|s| s.as_ref()) == Some("dsl.optional")
    {
        if annotation.len() != 2 {
            bail!("dsl.optional takes 1 argument, found {}", annotation.len() - 1);
        }
        let argument_type = match parse_argument_type(c_type, source, None, integer_constants)? {
            MetalArgumentType::Shared(Some(dimensions)) => MetalArgumentType::DynamicShared(dimensions),
            ty @ (MetalArgumentType::Device | MetalArgumentType::Constant) => ty,
            _ => bail!("Only a buffer, a constant or a threadgroup array can be optional"),
        };
        return Ok((argument_type, Some(annotation[1].clone())));
    }

    let argument_type = parse_argument_type(c_type, source, annotation, integer_constants)?;
    Ok((argument_type, None))
}

fn parse_argument_type(
    c_type: &str,
    source: &str,
    annotation: Option<&[Box<str>]>,
    integer_constants: &IntegerConstants,
) -> anyhow::Result<MetalArgumentType> {
    if let Some(annotation) = annotation {
        let mut annotation = annotation.to_vec();
        if annotation.is_empty() {
            bail!("empty annotation");
        }
        let annotation_key = annotation.remove(0);

        return match &*annotation_key {
            "dsl.threadgroup" => {
                if !c_type.contains("threadgroup") || !c_type.ends_with('*') {
                    bail!("THREADGROUP requires a threadgroup pointer");
                }
                let [count] = annotation.as_slice() else {
                    bail!("THREADGROUP requires one element count");
                };
                Ok(MetalArgumentType::DynamicShared(count.clone()))
            },
            "dsl.specialize" => {
                if !annotation.is_empty() {
                    bail!("{annotation_key} takes no arguments, got {}", annotation.len());
                }
                let rust_type = MetalArgument::scalar_type_to_rust(c_type)?;
                Ok(MetalArgumentType::Specialize {
                    ty: rust_type,
                    initializer: None,
                })
            },
            "dsl.autospecialize" => {
                if annotation.len() != 1 {
                    bail!("dsl.autospecialize requires 1 expression, got {}", annotation.len());
                }
                Ok(MetalArgumentType::Specialize {
                    ty: MetalArgument::scalar_type_to_rust(c_type)?,
                    initializer: Some(annotation.remove(0)),
                })
            },
            "dsl.axis" => {
                if annotation.len() != 2 {
                    bail!("dsl.axis requires 2 arguments, got {}", annotation.len());
                }
                Ok(MetalArgumentType::Axis(
                    expand_integer_constants(&annotation[0], integer_constants),
                    annotation.remove(1),
                ))
            },
            "dsl.groups" => {
                if annotation.len() != 1 {
                    bail!("dsl.groups requires 1 argument, got {}", annotation.len());
                }
                let dim = annotation.remove(0);
                match dim.as_ref() {
                    "INDIRECT" => Ok(MetalArgumentType::Groups(MetalGroupsType::Indirect)),
                    _ => Ok(MetalArgumentType::Groups(MetalGroupsType::Direct(dim))),
                }
            },
            "dsl.threads" => {
                if annotation.len() != 1 {
                    bail!("dsl.threads requires 1 argument, got {}", annotation.len());
                }
                Ok(MetalArgumentType::Threads(annotation.remove(0)))
            },
            _ => bail!("unknown annotation: {annotation_key}"),
        };
    }

    if c_type == "ThreadContext" || c_type == "const ThreadContext" {
        return Ok(MetalArgumentType::ThreadContext);
    }

    if c_type.contains("device") && c_type.contains('*') && !c_type.contains('&') {
        return Ok(MetalArgumentType::Device);
    }

    if let ["const", "constant", _, "&" | "*"] = c_type.split_whitespace().collect::<Vec<_>>().as_slice() {
        return Ok(MetalArgumentType::Constant);
    }

    if c_type.contains("threadgroup") && c_type.contains('*') {
        let lbracket = source.find('[').context("threadgroup missing size bracket")? + 1;
        let rbracket = source.rfind(']').context("threadgroup missing size bracket")?;
        return Ok(MetalArgumentType::Shared(Some(expand_integer_constants(
            &source[lbracket..rbracket],
            integer_constants,
        ))));
    }

    if c_type.contains("threadgroup") && c_type.contains('&') {
        return Ok(MetalArgumentType::Shared(None));
    }

    bail!("cannot parse c type: {}", c_type);
}

#[derive(Debug)]
pub struct MetalTemplateParameter {
    pub name: Box<str>,
    pub ty: KernelParameterType,
    pub variants: Box<[Box<str>]>,
    pub initializer: Option<Box<str>>,
}

impl MetalTemplateParameter {
    fn to_parameter(&self) -> KernelParameter {
        KernelParameter {
            name: self.name.clone(),
            ty: self.ty.clone(),
        }
    }
}

#[derive(Debug)]
pub struct MetalKernelInfo {
    pub public: bool,
    pub persistent: bool,
    pub name: KernelName,
    pub arguments: Box<[MetalArgument]>,
    pub variants: Option<Box<[MetalTemplateParameter]>>,
    pub constraints: Box<[Box<str>]>,
    pub requirements: Box<[Box<str>]>,
}

impl MetalKernelInfo {
    pub fn has_axis(&self) -> bool {
        self.arguments.iter().any(|a| matches!(&a.argument_type, MetalArgumentType::Axis(..)))
    }

    pub fn has_groups(&self) -> bool {
        self.arguments.iter().any(|a| matches!(&a.argument_type, MetalArgumentType::Groups(_)))
    }

    pub fn has_groups_direct(&self) -> bool {
        self.arguments.iter().any(|a| matches!(&a.argument_type, MetalArgumentType::Groups(MetalGroupsType::Direct(_))))
    }

    pub fn has_groups_indirect(&self) -> bool {
        self.arguments.iter().any(|a| matches!(&a.argument_type, MetalArgumentType::Groups(MetalGroupsType::Indirect)))
    }

    pub fn has_threads(&self) -> bool {
        self.arguments.iter().any(|a| matches!(&a.argument_type, MetalArgumentType::Threads(_)))
    }

    pub fn has_thread_context(&self) -> bool {
        self.arguments.iter().any(|a| matches!(&a.argument_type, MetalArgumentType::ThreadContext))
    }

    pub fn to_kernel(&self) -> Option<Kernel> {
        if !self.public {
            return None;
        }

        let mut indirect_flag = false;

        Some(Kernel {
            name: self.name.clone(),
            parameters: self
                .variants
                .as_ref()
                .map(|v| v.iter().filter(|p| p.initializer.is_none()).map(|p| p.to_parameter()).collect::<Vec<_>>())
                .unwrap_or_default()
                .into_iter()
                .chain(self.arguments.iter().filter_map(|a| a.to_parameter()))
                .collect(),
            arguments: self.arguments.iter().filter_map(|a| a.to_common_argument(&mut indirect_flag)).collect(),
        })
    }
}

impl MetalKernelInfo {
    pub fn from_ast_node_and_source(
        node: MetalAstNode,
        source: &str,
    ) -> anyhow::Result<Option<Self>> {
        let (is_template, template_parameters, node) = if matches!(node.kind, MetalAstKind::FunctionTemplateDecl) {
            let mut template_parameters = Vec::new();
            let mut function_node = None;

            for child in node.inner {
                match child.kind {
                    MetalAstKind::TemplateTypeParmDecl {
                        name,
                    } => {
                        template_parameters.push((name, None));
                    },
                    MetalAstKind::NonTypeTemplateParmDecl {
                        name,
                        ty,
                    } => {
                        template_parameters.push((name, Some(ty)));
                    },
                    MetalAstKind::FunctionDecl {
                        name: _,
                    } => {
                        function_node = Some(child);
                    },
                    _ => (),
                }
            }

            let node = function_node.context("unexpected kind of root node: template without function")?;

            (true, template_parameters, node)
        } else if matches!(node.kind, MetalAstKind::FunctionDecl { .. }) {
            (false, Vec::new(), node)
        } else {
            return Ok(None);
        };

        let MetalAstKind::FunctionDecl {
            name,
        } = node.kind
        else {
            bail!("unexpected kind of root node: function expected, but {:?} found", node.kind);
        };

        let mut arg_nodes = Vec::new();
        let mut annotations = Vec::new();

        for node in node.inner {
            match node.kind {
                MetalAstKind::ParmVarDecl {
                    name: _,
                    range: _,
                    ty: _,
                } => arg_nodes.push(node),
                MetalAstKind::AnnotateAttr => annotations.push(annotation_from_ast_node(node)?),
                _ => (),
            }
        }

        let annotations = annotations
            .into_iter()
            .map(|a| {
                if !a.is_empty() {
                    let mut a = a.into_vec();
                    Ok((a.remove(0), a.into_boxed_slice()))
                } else {
                    bail!("zero length annotation");
                }
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        if !annotations.iter().any(|(k, _)| k.as_ref() == "dsl.kernel") {
            return Ok(None);
        }

        let template_parameters = template_parameters
            .into_iter()
            .map(|(name, ty)| Ok((name.context("template parameter missing name")?, ty)))
            .collect::<anyhow::Result<Vec<_>>>()?;

        let public = annotations.iter().any(|(k, _)| k.as_ref() == "dsl.public");
        let persistent = annotations.iter().any(|(k, _)| k.as_ref() == "dsl.persistent");

        let variants: Box<[_]> = annotations
            .iter()
            .filter(|(k, _)| matches!(k.as_ref(), "dsl.variants" | "dsl.autovariants"))
            .map(|(k, v)| {
                let (variant_name, initializer, variant_values) = match (k.as_ref(), v.as_ref()) {
                    ("dsl.variants", [name, values]) => (name, None, values),
                    ("dsl.autovariants", [name, expr, values]) => (name, Some(expr.clone()), values),
                    _ => bail!("malformed {k} annotation"),
                };

                let variant_values = variant_values.split(',').map(|v| v.trim().into()).collect::<Box<[Box<str>]>>();

                Ok((variant_name.clone(), variant_values, initializer))
            })
            .collect::<anyhow::Result<_>>()?;

        let has_variants = !variants.is_empty();
        if has_variants != is_template {
            bail!("mismatch between AST nodes and variants annotation");
        }

        let variants: Option<Box<[MetalTemplateParameter]>> = if is_template {
            let template_names = template_parameters.iter().map(|(name, _)| name.as_ref()).collect::<Vec<_>>();
            let variant_names = variants.iter().map(|(name, _, _)| name.as_ref()).collect::<Vec<_>>();
            if template_names != variant_names {
                bail!("template parameters {:?} do not match dsl.variants order {:?}", template_names, variant_names);
            }

            Some(
                template_parameters
                    .into_iter()
                    .zip(variants)
                    .map(|((name, ty), (v_name, variants, initializer))| {
                        assert_eq!(name, v_name);

                        Ok(MetalTemplateParameter {
                            name,
                            ty: match ty {
                                None => KernelParameterType::Type,
                                Some(ntt) => KernelParameterType::Value(MetalArgument::scalar_type_to_rust(
                                    ntt.desugared_qual_type.unwrap_or(ntt.qual_type).as_ref(),
                                )?),
                            },
                            variants,
                            initializer,
                        })
                    })
                    .collect::<anyhow::Result<_>>()?,
            )
        } else {
            None
        };

        let constraints: Box<[_]> = annotations
            .iter()
            .filter(|(k, _)| k.as_ref() == "dsl.constraint")
            .map(|(_, v)| {
                let [constraint_expr] = v.as_ref() else {
                    bail!("malformed dsl.constraint annotation");
                };

                Ok(constraint_expr.clone())
            })
            .collect::<anyhow::Result<_>>()?;

        // Kernel arguments and template parameters shadow file-scope constants.
        let integer_constants: IntegerConstants = integer_constants_from_source(source)
            .into_iter()
            .filter(|(name, _)| {
                let is_parameter = variants.iter().flatten().any(|v| v.name == *name);
                let is_argument = arg_nodes.iter().any(|arg| match &arg.kind {
                    MetalAstKind::ParmVarDecl {
                        name: Some(arg_name),
                        ..
                    } => arg_name == name,
                    _ => false,
                });
                !is_parameter && !is_argument
            })
            .collect();

        let requirements: Box<[_]> = annotations
            .iter()
            .filter(|(k, _)| k.as_ref() == "dsl.require")
            .map(|(_, v)| {
                let [requirement_expr] = v.as_ref() else {
                    bail!("malformed dsl.require annotation");
                };

                Ok(expand_integer_constants(requirement_expr, &integer_constants))
            })
            .collect::<anyhow::Result<_>>()?;

        let arguments = arg_nodes
            .into_iter()
            .map(|an| MetalArgument::from_ast_node_and_source(an, source, &integer_constants))
            .collect::<anyhow::Result<Box<[_]>>>()?;

        Ok(Some(MetalKernelInfo {
            public,
            persistent,
            name: KernelName::from(name),
            arguments,
            variants,
            constraints,
            requirements,
        }))
    }
}
