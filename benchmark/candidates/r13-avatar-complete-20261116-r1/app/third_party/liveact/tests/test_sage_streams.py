"""Integration gate for the isolated SageAttention current-stream build."""
import os
import pytest
torch = pytest.importorskip("torch")


@pytest.mark.skipif(not torch.cuda.is_available() or
                    os.environ.get('LIVEACT_TEST_STREAM_SAFE_SAGE') != '1',
                    reason='Requires the stream-safe CUDA profile')
@pytest.mark.parametrize('layout', ['NHD', 'HND'])
def test_sage_consumes_side_stream_producers_and_graph_replays(layout):
    pytest.importorskip('sageattention')
    from sageattention import sageattn
    shape = (1, 256, 4, 128) if layout == 'NHD' else (1, 4, 256, 128)
    with torch.inference_mode():
        reference_inputs = [torch.randn(shape, device='cuda', dtype=torch.bfloat16)
                            for _ in range(3)]
        reference = sageattn(*reference_inputs, tensor_layout=layout)
        inputs = [torch.full_like(x, float('nan')) for x in reference_inputs]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.cuda._sleep(5_000_000)
            for destination, source in zip(inputs, reference_inputs):
                destination.copy_(source)
            result = sageattn(*inputs, tensor_layout=layout)
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(result, reference, rtol=0, atol=0, equal_nan=False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = sageattn(*inputs, tensor_layout=layout)
        graph.replay()
        torch.testing.assert_close(captured, reference, rtol=0, atol=0, equal_nan=False)
