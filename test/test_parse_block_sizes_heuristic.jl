module TestParseBlockSizesHeuristic

using MPIStaticCondensations: parse_block_sizes_heuristic, LevelMultiplier, FastSlow
using Test

function test_parse_block_sizes_heuristic()
    @testset "parse_block_sizes_heuristic, ind_type=$ind_type" for ind_type ∈ (Int32, Int64)
        @test parse_block_sizes_heuristic("", ind_type) === nothing

        @test parse_block_sizes_heuristic("FastSlow", ind_type) == FastSlow{ind_type}()
        @test parse_block_sizes_heuristic("FastSlow()", ind_type) == FastSlow{ind_type}()
        @test parse_block_sizes_heuristic("FastSlow(3)", ind_type) == FastSlow{ind_type}(3)
        @test parse_block_sizes_heuristic("FastSlow(3, 5)", ind_type) == FastSlow{ind_type}(3, 5)
        @test parse_block_sizes_heuristic("FastSlow(3,5)", ind_type) == FastSlow{ind_type}(3, 5)
        @test parse_block_sizes_heuristic(" FastSlow( 3,5 ) ", ind_type) == FastSlow{ind_type}(3, 5)
        @test_throws MethodError parse_block_sizes_heuristic("FastSlow(3, 5, 7)", ind_type)

        @test parse_block_sizes_heuristic("LevelMultiplier", ind_type) == LevelMultiplier{ind_type}()
        @test parse_block_sizes_heuristic("LevelMultiplier()", ind_type) == LevelMultiplier{ind_type}()
        @test parse_block_sizes_heuristic("LevelMultiplier(3)", ind_type) == LevelMultiplier{ind_type}(3)
        @test parse_block_sizes_heuristic(" LevelMultiplier( 3  ) ", ind_type) == LevelMultiplier{ind_type}(3)
        @test_throws MethodError parse_block_sizes_heuristic("LevelMultiplier(3, 5)", ind_type)

        @test parse_block_sizes_heuristic("[[2,2], [4,8]]", ind_type) == [ind_type[2, 2], ind_type[4, 8]]
        @test parse_block_sizes_heuristic("[[2, 2], [4, 8]]", ind_type) == [ind_type[2, 2], ind_type[4, 8]]
        @test parse_block_sizes_heuristic("[[ 2, 2], [ 4, 8]]", ind_type) == [ind_type[2, 2], ind_type[4, 8]]
        @test parse_block_sizes_heuristic("[[2, 2 ], [4, 8 ]]", ind_type) == [ind_type[2, 2], ind_type[4, 8]]
        @test parse_block_sizes_heuristic(" [[2,2], [4,8]] ", ind_type) == [ind_type[2, 2], ind_type[4, 8]]
        @test parse_block_sizes_heuristic(" [  [ 2 , 2  ]  , [    4 ,  8]  ]   ", ind_type) == [ind_type[2, 2], ind_type[4, 8]]
        @test parse_block_sizes_heuristic("[[2,2,3], [4,8,12], [5,9,16]]", ind_type) == [ind_type[2, 2, 3], ind_type[4, 8, 12], ind_type[5, 9, 16]]
        @test_throws ErrorException parse_block_sizes_heuristic("[[2,2], [4,8]", ind_type)
        @test_throws ErrorException parse_block_sizes_heuristic("[2,2], [4,8]]", ind_type)
        @test_throws ErrorException parse_block_sizes_heuristic("[[2,2] [4,8]]", ind_type)
        @test_throws ErrorException parse_block_sizes_heuristic("[[2,2], foo [4,8]]", ind_type)
        @test_throws ErrorException parse_block_sizes_heuristic("[[2,2], 42 [4,8]]", ind_type)

        @test_throws ErrorException parse_block_sizes_heuristic("foo", ind_type)
    end
end

end # TestParseBlockSizesHeuristic

using .TestParseBlockSizesHeuristic
TestParseBlockSizesHeuristic.test_parse_block_sizes_heuristic()
