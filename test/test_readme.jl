# Runs the example in the README, so that a change in a dependency that breaks
# it fails the tests.
@testset "README example" begin
    readme = read(joinpath(@__DIR__, "..", "README.md"), String)
    code = match(r"## Example.*?```julia\n(.*?)```"s, readme).captures[1]
    result = Core.eval(Module(:ReadmeExample), Meta.parseall(code))
    @test result.lower < result.effect < result.upper
    @test 0.4 < result.effect < 0.8
    @test result.upper - result.lower < 0.3
end
