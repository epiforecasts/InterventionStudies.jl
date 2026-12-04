using Aqua
using ExplicitImports

@testset "quality" begin
    Aqua.test_all(InterventionStudies)
    @test check_no_implicit_imports(InterventionStudies) === nothing
    @test check_no_stale_explicit_imports(InterventionStudies) === nothing
end
