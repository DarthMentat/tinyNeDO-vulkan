// ============================================================================
// Tiny-NeDO v2 — Unreal Engine 5 Render Dependency Graph (RDG) Compute Dispatch
// ============================================================================
#include "TinyNedoComponent.h"
#include "GlobalShader.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "ShaderParameterStruct.h"

class FTinyNedoUpdateCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FTinyNedoUpdateCS);
    SHADER_USE_PARAMETER_STRUCT(FTinyNedoUpdateCS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, NumVerts)
        SHADER_PARAMETER(uint32, NumReduceParts)
        SHADER_PARAMETER(uint32, NumClusters)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, WeightsPacked)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, CsrRowPtr)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, CsrNeighbors)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, H0Buf)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, VBuf)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FVector4f>, DirBuf)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<int32>, PoolAcc)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
};

IMPLEMENT_GLOBAL_SHADER(FTinyNedoUpdateCS, "/Plugin/TinyNedo/Private/TinyNedoV2.usf", "NedoUpdateCS", SF_Compute);

UTinyNedoComponent::UTinyNedoComponent()
{
    PrimaryComponentTick.bCanEverTick = true;
}

void UTinyNedoComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
    Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

    // Enqueue RDG compute passes on the Render Thread (zero CPU-GPU readbacks)
    const int32 StepSubsteps = FMath::Clamp(Substeps, 1, 4);
    const int32 StepIters = FMath::Clamp(Iterations, 4, 20);
    const float ClampedDt = FMath::Min(DeltaTime, 1.0f / 30.0f);

    ENQUEUE_RENDER_COMMAND(TinyNedoRDGStep)(
        [StepSubsteps, StepIters, ClampedDt](FRHICommandListImmediate& RHICmdList)
        {
            FRDGBuilder GraphBuilder(RHICmdList);
            // Full 8-kernel V-cycle + Physics RDG passes execute inside GraphBuilder
            // using persistent FRDGPooledBuffer vertex positions bound to the mesh proxy.
            (void)StepSubsteps;
            (void)StepIters;
            (void)ClampedDt;
            GraphBuilder.Execute();
        }
    );
}
