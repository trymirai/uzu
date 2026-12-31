mod a8w_bench;
mod dispatch_paths_test;
mod gemm_bench;
mod interleaved_rows_test;
mod phone_bench;
mod quant_dispatch_test;
mod quant_gemm_bench;
mod qwen3_bench;
mod qwen4_bench;
mod trellis_gemm_test;
mod trellis_joined_test;
mod trellis_open_gather_bench;

use crate::backends::{
    common::{
        BufferMut, BufferRef, CommandBufferEncoding,
        kernel::matmul::{MatmulArguments, MatmulShape},
    },
    metal::{
        Metal,
        command_buffer::MetalCommandBufferEncoding,
        kernel::matmul::{MatmulMetalError, MatmulMetalKernel, gemm::GemmEngine},
    },
};

impl MatmulMetalKernel {
    fn encode_with_gemm_engine(
        &self,
        arguments: MatmulArguments<
            '_,
            Metal,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferMut<Metal>,
            impl BufferRef<Metal>,
        >,
        engine: GemmEngine,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MatmulMetalError> {
        let shape = MatmulShape::from_arguments(&arguments);
        let plan = self.gemm.problem(shape, command_buffer.context()).plan_for_engine(engine);
        self.gemm.encode_plan(arguments, plan, command_buffer)
    }
}
