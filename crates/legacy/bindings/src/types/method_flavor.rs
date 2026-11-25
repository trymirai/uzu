#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub enum MethodFlavor {
    Plain,
    Factory,
    FactoryWithCallback,
    Getter,
    StreamNext,
}
